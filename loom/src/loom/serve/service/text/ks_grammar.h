// ks_grammar.h -- KS structured outputs for loom-serve: a GBNF/EBNF subset compiled to a lazily built byte DFA,
// used to constrain the selected token of a generating row. Header-only (static functions), no dependencies beyond
// libc, so the server patch includes it from model.c and the standalone tests include it directly.
//
// Grammar subset (everything ks-ai recordGrammar emits, plus the obvious closure of it):
//   rule    ::= NAME "::=" alt            (one rule per line; "root" is the start rule; names [A-Za-z0-9_-]+)
//   alt     ::= seq ("|" seq)*
//   seq     ::= item*
//   item    ::= atom ("?" | "*" | "+" | "{" m "}" | "{" m "," n? "}")?
//   atom    ::= "\"" literal "\"" | "[" "^"? class "]" | NAME | "(" alt ")"
// Escapes in literals and classes: \n \t \r \\ \" \] \[ \- and any other \x = x. Rules may reference rules defined
// later; recursion is rejected (every KS grammar is regular). Bytes, not code points: a class matches single bytes.
//
// Use:
//   ksg_grammar_t* g; ksg_compile(text, len, &g, err, sizeof err)   (NULL on error, err filled)
//   int s = ksg_start(g);  s = ksg_step(g, s, byte) (-1 = dead);  ksg_accepting(g, s)
// DFA states are built on demand and kept for the grammar's lifetime (bounded by KSG_MAX_DFA_STATES).
#ifndef KS_GRAMMAR_H_
#define KS_GRAMMAR_H_

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#define KSG_MAX_NFA_STATES (1 << 21)
#define KSG_MAX_DFA_STATES 200000
#define KSG_MAX_DEPTH 64

// ---------------------------------------------------------------- AST
enum { KSG_LIT, KSG_CLASS, KSG_REF, KSG_SEQ, KSG_ALT, KSG_REP };
typedef struct ksg_node_t {
  int type;
  int min, max;            // KSG_REP (max -1 = unbounded)
  int ref;                 // KSG_REF: rule index
  int len;                 // KSG_LIT: byte count
  uint8_t* lit;            // KSG_LIT
  uint32_t set[8];         // KSG_CLASS
  int count, cap;          // KSG_SEQ / KSG_ALT / KSG_REP children
  struct ksg_node_t** kids;
} ksg_node_t;

typedef struct {
  char name[64];
  ksg_node_t* body;
  int defined;
} ksg_rule_t;

// ---------------------------------------------------------------- NFA (Thompson; each state: up to 2 epsilons or
// one byte-set edge)
typedef struct {
  int32_t eps0, eps1;  // -1 none
  int32_t next;        // target of the set edge, -1 none
  int32_t set;         // index into sets
} ksg_nstate_t;

typedef struct {
  // DFA state = epsilon-closed sorted NFA set
  int32_t* members;  // offsets into a shared pool
  int32_t count;
} ksg_dset_t;

typedef struct ksg_grammar_t {
  ksg_rule_t* rules;
  int rule_count, rule_cap;
  ksg_node_t** nodes;  // every allocated node, for freeing
  int node_count, node_cap;
  ksg_nstate_t* ns;
  int n_count, n_cap;
  uint32_t (*sets)[8];
  int set_count, set_cap;
  int accept;  // NFA accept state
  int start_nfa;
  // DFA
  int32_t* trans;    // [d_cap][256], -2 unknown, -1 dead
  uint8_t* acc;      // [d_cap]
  int32_t* d_off;    // [d_cap] offset into pool
  int32_t* d_len;    // [d_cap]
  int d_count, d_cap;
  int32_t* pool;
  size_t pool_len, pool_cap;
  int32_t* hash;     // open addressing, -1 empty
  size_t hash_cap;
  // scratch
  int32_t* stack;
  uint32_t* mark;
  uint32_t mark_gen;
  int32_t* tmp;
  int failed;  // DFA growth limit reached
} ksg_grammar_t;

// ---------------------------------------------------------------- small helpers
static void* ksg_grow(void* p, int* cap, int need, size_t elem) {
  if (need <= *cap) return p;
  int nc = *cap ? *cap : 16;
  while (nc < need) nc *= 2;
  void* q = realloc(p, (size_t)nc * elem);
  if (!q) return NULL;
  *cap = nc;
  return q;
}

static ksg_node_t* ksg_node(ksg_grammar_t* g, int type) {
  ksg_node_t* n = (ksg_node_t*)calloc(1, sizeof(ksg_node_t));
  if (!n) return NULL;
  n->type = type;
  ksg_node_t** nn = (ksg_node_t**)ksg_grow(g->nodes, &g->node_cap, g->node_count + 1, sizeof(*nn));
  if (!nn) { free(n); return NULL; }
  g->nodes = nn;
  g->nodes[g->node_count++] = n;
  return n;
}

static int ksg_add_kid(ksg_node_t* p, ksg_node_t* k) {
  ksg_node_t** kk = (ksg_node_t**)ksg_grow(p->kids, &p->cap, p->count + 1, sizeof(*kk));
  if (!kk) return 0;
  p->kids = kk;
  p->kids[p->count++] = k;
  return 1;
}

// ---------------------------------------------------------------- parser
typedef struct {
  const char* s;
  size_t i, n;
  ksg_grammar_t* g;
  char* err;
  size_t err_size;
  int line;
} ksg_parser_t;

static int ksg_fail(ksg_parser_t* p, const char* msg) {
  if (p->err && p->err_size) snprintf(p->err, p->err_size, "grammar line %d: %s", p->line, msg);
  return 0;
}

// Skips spaces and tabs; newlines too unless stop_at_newline. A newline ends a rule unless the next line continues
// it (does not look like "NAME ::=").
static void ksg_ws(ksg_parser_t* p) {
  while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\r')) p->i++;
}

static int ksg_is_name(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

// True when position i starts "NAME ::=" (a new rule).
static int ksg_rule_start(ksg_parser_t* p, size_t i) {
  size_t j = i;
  while (j < p->n && (p->s[j] == ' ' || p->s[j] == '\t')) j++;
  size_t k = j;
  while (k < p->n && ksg_is_name(p->s[k])) k++;
  if (k == j) return 0;
  while (k < p->n && (p->s[k] == ' ' || p->s[k] == '\t')) k++;
  return k + 3 <= p->n && memcmp(p->s + k, "::=", 3) == 0;
}

// Whitespace inside a rule, including newlines followed by a continuation line.
static void ksg_ws_rule(ksg_parser_t* p) {
  for (;;) {
    ksg_ws(p);
    if (p->i < p->n && p->s[p->i] == '#') {  // comment to end of line
      while (p->i < p->n && p->s[p->i] != '\n') p->i++;
    }
    if (p->i < p->n && p->s[p->i] == '\n') {
      size_t j = p->i + 1;
      // blank lines or a new rule end the current rule
      size_t k = j;
      while (k < p->n && (p->s[k] == ' ' || p->s[k] == '\t' || p->s[k] == '\r')) k++;
      if (k >= p->n || p->s[k] == '\n' || ksg_rule_start(p, j)) return;
      p->i = j;
      p->line++;
      continue;
    }
    return;
  }
}

static int ksg_rule_index(ksg_grammar_t* g, const char* name, size_t len) {
  if (len >= sizeof(g->rules[0].name)) return -1;
  for (int r = 0; r < g->rule_count; ++r) {
    if (strlen(g->rules[r].name) == len && memcmp(g->rules[r].name, name, len) == 0) return r;
  }
  ksg_rule_t* rr = (ksg_rule_t*)ksg_grow(g->rules, &g->rule_cap, g->rule_count + 1, sizeof(ksg_rule_t));
  if (!rr) return -1;
  g->rules = rr;
  memset(&g->rules[g->rule_count], 0, sizeof(ksg_rule_t));
  memcpy(g->rules[g->rule_count].name, name, len);
  return g->rule_count++;
}

static int ksg_escape(ksg_parser_t* p, uint8_t* out) {
  if (p->i >= p->n) return ksg_fail(p, "dangling escape");
  char c = p->s[p->i++];
  switch (c) {
    case 'n': *out = '\n'; break;
    case 't': *out = '\t'; break;
    case 'r': *out = '\r'; break;
    case 'x': {
      if (p->i + 2 > p->n) return ksg_fail(p, "bad \\x escape");
      unsigned v = 0;
      for (int k = 0; k < 2; ++k) {
        char h = p->s[p->i++];
        v <<= 4;
        if (h >= '0' && h <= '9') v |= (unsigned)(h - '0');
        else if (h >= 'a' && h <= 'f') v |= (unsigned)(h - 'a' + 10);
        else if (h >= 'A' && h <= 'F') v |= (unsigned)(h - 'A' + 10);
        else return ksg_fail(p, "bad \\x escape");
      }
      *out = (uint8_t)v;
      break;
    }
    default: *out = (uint8_t)c; break;
  }
  return 1;
}

static ksg_node_t* ksg_alt(ksg_parser_t* p, int depth);

static ksg_node_t* ksg_atom(ksg_parser_t* p, int depth) {
  ksg_grammar_t* g = p->g;
  if (p->i >= p->n) { ksg_fail(p, "unexpected end"); return NULL; }
  char c = p->s[p->i];
  if (c == '"') {
    p->i++;
    ksg_node_t* n = ksg_node(g, KSG_LIT);
    if (!n) return NULL;
    size_t cap = 16;
    n->lit = (uint8_t*)malloc(cap);
    if (!n->lit) return NULL;
    for (;;) {
      if (p->i >= p->n || p->s[p->i] == '\n') { ksg_fail(p, "unterminated literal"); return NULL; }
      char ch = p->s[p->i++];
      if (ch == '"') break;
      uint8_t b = (uint8_t)ch;
      if (ch == '\\' && !ksg_escape(p, &b)) return NULL;
      if ((size_t)n->len + 1 > cap) {
        cap *= 2;
        uint8_t* q = (uint8_t*)realloc(n->lit, cap);
        if (!q) return NULL;
        n->lit = q;
      }
      n->lit[n->len++] = b;
    }
    return n;
  }
  if (c == '[') {
    p->i++;
    ksg_node_t* n = ksg_node(g, KSG_CLASS);
    if (!n) return NULL;
    int negate = 0;
    if (p->i < p->n && p->s[p->i] == '^') { negate = 1; p->i++; }
    int first = 1;
    for (;;) {
      if (p->i >= p->n || p->s[p->i] == '\n') { ksg_fail(p, "unterminated class"); return NULL; }
      char ch = p->s[p->i++];
      if (ch == ']' && !first) break;
      first = 0;
      uint8_t lo = (uint8_t)ch;
      if (ch == '\\' && !ksg_escape(p, &lo)) return NULL;
      uint8_t hi = lo;
      if (p->i + 1 < p->n && p->s[p->i] == '-' && p->s[p->i + 1] != ']') {
        p->i++;
        char ch2 = p->s[p->i++];
        hi = (uint8_t)ch2;
        if (ch2 == '\\' && !ksg_escape(p, &hi)) return NULL;
        if (hi < lo) { ksg_fail(p, "reversed class range"); return NULL; }
      }
      for (unsigned b = lo; b <= hi; ++b) n->set[b >> 5] |= 1u << (b & 31);
    }
    if (negate) for (int k = 0; k < 8; ++k) n->set[k] = ~n->set[k];
    return n;
  }
  if (c == '(') {
    p->i++;
    ksg_node_t* n = ksg_alt(p, depth + 1);
    if (!n) return NULL;
    ksg_ws_rule(p);
    if (p->i >= p->n || p->s[p->i] != ')') { ksg_fail(p, "missing )"); return NULL; }
    p->i++;
    return n;
  }
  if (ksg_is_name(c)) {
    size_t j = p->i;
    while (p->i < p->n && ksg_is_name(p->s[p->i])) p->i++;
    ksg_node_t* n = ksg_node(g, KSG_REF);
    if (!n) return NULL;
    n->ref = ksg_rule_index(g, p->s + j, p->i - j);
    if (n->ref < 0) { ksg_fail(p, "rule name too long"); return NULL; }
    return n;
  }
  ksg_fail(p, "unexpected character");
  return NULL;
}

static int ksg_number(ksg_parser_t* p, int* out) {
  ksg_ws(p);
  if (p->i >= p->n || p->s[p->i] < '0' || p->s[p->i] > '9') return 0;
  long v = 0;
  while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') {
    v = v * 10 + (p->s[p->i++] - '0');
    if (v > 100000) return 0;
  }
  *out = (int)v;
  ksg_ws(p);
  return 1;
}

static ksg_node_t* ksg_item(ksg_parser_t* p, int depth) {
  ksg_node_t* a = ksg_atom(p, depth);
  if (!a) return NULL;
  for (;;) {
    if (p->i >= p->n) return a;
    char c = p->s[p->i];
    int mn, mx;
    if (c == '?') { mn = 0; mx = 1; p->i++; }
    else if (c == '*') { mn = 0; mx = -1; p->i++; }
    else if (c == '+') { mn = 1; mx = -1; p->i++; }
    else if (c == '{') {
      p->i++;
      if (!ksg_number(p, &mn)) { ksg_fail(p, "bad repetition"); return NULL; }
      mx = mn;
      if (p->i < p->n && p->s[p->i] == ',') {
        p->i++;
        if (!ksg_number(p, &mx)) mx = -1;
      }
      if (p->i >= p->n || p->s[p->i] != '}' || (mx >= 0 && mx < mn)) { ksg_fail(p, "bad repetition"); return NULL; }
      p->i++;
    } else {
      return a;
    }
    ksg_node_t* r = ksg_node(p->g, KSG_REP);
    if (!r || !ksg_add_kid(r, a)) return NULL;
    r->min = mn;
    r->max = mx;
    a = r;
  }
}

static ksg_node_t* ksg_seq(ksg_parser_t* p, int depth) {
  ksg_node_t* s = ksg_node(p->g, KSG_SEQ);
  if (!s) return NULL;
  for (;;) {
    ksg_ws_rule(p);
    if (p->i >= p->n) break;
    char c = p->s[p->i];
    if (c == '|' || c == ')' || c == '\n') break;
    ksg_node_t* it = ksg_item(p, depth);
    if (!it || !ksg_add_kid(s, it)) return NULL;
  }
  return s;
}

static ksg_node_t* ksg_alt(ksg_parser_t* p, int depth) {
  if (depth > KSG_MAX_DEPTH) { ksg_fail(p, "nesting too deep"); return NULL; }
  ksg_node_t* a = ksg_node(p->g, KSG_ALT);
  if (!a) return NULL;
  for (;;) {
    ksg_node_t* s = ksg_seq(p, depth);
    if (!s || !ksg_add_kid(a, s)) return NULL;
    ksg_ws_rule(p);
    if (p->i < p->n && p->s[p->i] == '|') { p->i++; continue; }
    break;
  }
  return a;
}

static int ksg_parse(ksg_parser_t* p) {
  for (;;) {
    // skip blank lines and comments
    while (p->i < p->n) {
      char c = p->s[p->i];
      if (c == '\n') { p->line++; p->i++; }
      else if (c == ' ' || c == '\t' || c == '\r') p->i++;
      else if (c == '#') { while (p->i < p->n && p->s[p->i] != '\n') p->i++; }
      else break;
    }
    if (p->i >= p->n) break;
    size_t j = p->i;
    while (p->i < p->n && ksg_is_name(p->s[p->i])) p->i++;
    if (p->i == j) return ksg_fail(p, "expected a rule name");
    int r = ksg_rule_index(p->g, p->s + j, p->i - j);
    if (r < 0) return ksg_fail(p, "rule name too long");
    ksg_ws(p);
    if (p->i + 3 > p->n || memcmp(p->s + p->i, "::=", 3) != 0) return ksg_fail(p, "expected ::=");
    p->i += 3;
    if (p->g->rules[r].defined) return ksg_fail(p, "rule defined twice");
    ksg_node_t* body = ksg_alt(p, 0);
    if (!body) return 0;
    ksg_ws_rule(p);
    if (p->i < p->n && p->s[p->i] != '\n') return ksg_fail(p, "unexpected character after rule");
    p->g->rules[r].body = body;
    p->g->rules[r].defined = 1;
  }
  return 1;
}

// ---------------------------------------------------------------- NFA construction
static int ksg_nnew(ksg_grammar_t* g) {
  if (g->n_count >= KSG_MAX_NFA_STATES) return -1;
  ksg_nstate_t* q = (ksg_nstate_t*)ksg_grow(g->ns, &g->n_cap, g->n_count + 1, sizeof(ksg_nstate_t));
  if (!q) return -1;
  g->ns = q;
  g->ns[g->n_count] = (ksg_nstate_t){-1, -1, -1, -1};
  return g->n_count++;
}

static int ksg_set_index(ksg_grammar_t* g, const uint32_t set[8]) {
  for (int k = g->set_count - 1; k >= 0 && k >= g->set_count - 8; --k) {
    if (memcmp(g->sets[k], set, 32) == 0) return k;
  }
  uint32_t(*q)[8] = (uint32_t(*)[8])ksg_grow(g->sets, &g->set_cap, g->set_count + 1, 32);
  if (!q) return -1;
  g->sets = q;
  memcpy(g->sets[g->set_count], set, 32);
  return g->set_count++;
}

static int ksg_eps(ksg_grammar_t* g, int from, int to) {
  if (g->ns[from].eps0 < 0) g->ns[from].eps0 = to;
  else if (g->ns[from].eps1 < 0) g->ns[from].eps1 = to;
  else return 0;
  return 1;
}

// Builds node n between new states; returns 1 and sets *s,*e (e has no outgoing edges yet).
static int ksg_build(ksg_grammar_t* g, ksg_node_t* n, int* s, int* e, int depth, char* err, size_t err_size) {
  if (depth > KSG_MAX_DEPTH * 4) {
    snprintf(err, err_size, "grammar is recursive or nested too deeply");
    return 0;
  }
  int a = ksg_nnew(g);
  if (a < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
  switch (n->type) {
    case KSG_LIT: {
      int cur = a;
      for (int k = 0; k < n->len; ++k) {
        uint32_t set[8] = {0};
        set[n->lit[k] >> 5] |= 1u << (n->lit[k] & 31);
        int nx = ksg_nnew(g);
        int si = ksg_set_index(g, set);
        if (nx < 0 || si < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
        g->ns[cur].set = si;
        g->ns[cur].next = nx;
        cur = nx;
      }
      *s = a; *e = cur;
      return 1;
    }
    case KSG_CLASS: {
      int nx = ksg_nnew(g);
      int si = ksg_set_index(g, n->set);
      if (nx < 0 || si < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
      g->ns[a].set = si;
      g->ns[a].next = nx;
      *s = a; *e = nx;
      return 1;
    }
    case KSG_REF: {
      ksg_rule_t* r = &g->rules[n->ref];
      if (!r->defined) { snprintf(err, err_size, "undefined rule '%s'", r->name); return 0; }
      int s1, e1;
      if (!ksg_build(g, r->body, &s1, &e1, depth + 1, err, err_size)) return 0;
      ksg_eps(g, a, s1);
      *s = a; *e = e1;
      return 1;
    }
    case KSG_SEQ: {
      int cur = a;
      for (int k = 0; k < n->count; ++k) {
        int s1, e1;
        if (!ksg_build(g, n->kids[k], &s1, &e1, depth + 1, err, err_size)) return 0;
        ksg_eps(g, cur, s1);
        cur = e1;
      }
      *s = a; *e = cur;
      return 1;
    }
    case KSG_ALT: {
      if (n->count == 1) {
        int s1, e1;
        if (!ksg_build(g, n->kids[0], &s1, &e1, depth + 1, err, err_size)) return 0;
        ksg_eps(g, a, s1);
        *s = a; *e = e1;
        return 1;
      }
      int end = ksg_nnew(g);
      if (end < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
      int split = a;
      for (int k = 0; k < n->count; ++k) {
        int s1, e1;
        if (!ksg_build(g, n->kids[k], &s1, &e1, depth + 1, err, err_size)) return 0;
        ksg_eps(g, e1, end);
        if (k == n->count - 1) {
          ksg_eps(g, split, s1);
        } else {
          ksg_eps(g, split, s1);
          int nx = ksg_nnew(g);
          if (nx < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
          ksg_eps(g, split, nx);
          split = nx;
        }
      }
      // the last split received one eps for the last alternative only; fine
      *s = a; *e = end;
      return 1;
    }
    case KSG_REP: {
      ksg_node_t* kid = n->kids[0];
      int cur = a;
      for (int k = 0; k < n->min; ++k) {
        int s1, e1;
        if (!ksg_build(g, kid, &s1, &e1, depth + 1, err, err_size)) return 0;
        ksg_eps(g, cur, s1);
        cur = e1;
      }
      if (n->max < 0) {  // star loop: cur -> loop; loop -> kid -> loop; loop -> end
        int loop = ksg_nnew(g), end = ksg_nnew(g);
        if (loop < 0 || end < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
        ksg_eps(g, cur, loop);
        int s1, e1;
        if (!ksg_build(g, kid, &s1, &e1, depth + 1, err, err_size)) return 0;
        ksg_eps(g, loop, s1);
        ksg_eps(g, loop, end);
        ksg_eps(g, e1, loop);
        *s = a; *e = end;
        return 1;
      }
      int opt = n->max - n->min;
      if (opt == 0) { *s = a; *e = cur; return 1; }
      // nested optionals: cur -> (kid -> (kid -> ...)?)? ; every skip jumps to end
      int end = ksg_nnew(g);
      if (end < 0) { snprintf(err, err_size, "grammar too large"); return 0; }
      for (int k = 0; k < opt; ++k) {
        int s1, e1;
        if (!ksg_build(g, kid, &s1, &e1, depth + 1, err, err_size)) return 0;
        ksg_eps(g, cur, s1);
        ksg_eps(g, cur, end);
        cur = e1;
      }
      ksg_eps(g, cur, end);
      *s = a; *e = end;
      return 1;
    }
  }
  snprintf(err, err_size, "internal: bad node");
  return 0;
}

// ---------------------------------------------------------------- DFA (lazy subset construction)
static uint64_t ksg_hash_set(const int32_t* m, int count) {
  uint64_t h = 1469598103934665603ull ^ (uint64_t)count;
  for (int k = 0; k < count; ++k) { h ^= (uint32_t)m[k]; h *= 1099511628211ull; }
  return h;
}

static int ksg_cmp_i32(const void* a, const void* b) {
  int32_t x = *(const int32_t*)a, y = *(const int32_t*)b;
  return (x > y) - (x < y);
}

// Epsilon closure of the seeds in g->tmp[0..count) -> sorted, in g->tmp; returns count.
static int ksg_closure(ksg_grammar_t* g, int count) {
  if (++g->mark_gen == 0) { memset(g->mark, 0, (size_t)g->n_count * 4); g->mark_gen = 1; }
  int sp = 0, out = 0;
  for (int k = 0; k < count; ++k) {
    int v = g->tmp[k];
    if (g->mark[v] != g->mark_gen) { g->mark[v] = g->mark_gen; g->stack[sp++] = v; }
  }
  while (sp) {
    int v = g->stack[--sp];
    const ksg_nstate_t* st = &g->ns[v];
    // keep only states that matter: those with a byte edge, and the accept state
    if (st->next >= 0 || v == g->accept) g->tmp[out++] = v;
    int e[2] = {st->eps0, st->eps1};
    for (int j = 0; j < 2; ++j) {
      if (e[j] >= 0 && g->mark[e[j]] != g->mark_gen) { g->mark[e[j]] = g->mark_gen; g->stack[sp++] = e[j]; }
    }
  }
  qsort(g->tmp, (size_t)out, sizeof(int32_t), ksg_cmp_i32);
  return out;
}

static int ksg_rehash(ksg_grammar_t* g, size_t cap) {
  int32_t* h = (int32_t*)malloc(cap * sizeof(int32_t));
  if (!h) return 0;
  memset(h, 0xff, cap * sizeof(int32_t));
  for (int d = 0; d < g->d_count; ++d) {
    size_t at = ksg_hash_set(g->pool + g->d_off[d], g->d_len[d]) & (cap - 1);
    while (h[at] >= 0) at = (at + 1) & (cap - 1);
    h[at] = d;
  }
  free(g->hash);
  g->hash = h;
  g->hash_cap = cap;
  return 1;
}

// Finds or adds the DFA state for the closed set in g->tmp[0..count). -1 when empty (dead) or out of room.
static int ksg_intern(ksg_grammar_t* g, int count) {
  if (count == 0) return -1;
  uint64_t h = ksg_hash_set(g->tmp, count);
  size_t at = h & (g->hash_cap - 1);
  while (g->hash[at] >= 0) {
    int d = g->hash[at];
    if (g->d_len[d] == count && memcmp(g->pool + g->d_off[d], g->tmp, (size_t)count * 4) == 0) return d;
    at = (at + 1) & (g->hash_cap - 1);
  }
  if (g->d_count >= KSG_MAX_DFA_STATES) { g->failed = 1; return -1; }
  if (g->d_count + 1 > g->d_cap) {
    int nc = g->d_cap ? g->d_cap * 2 : 256;
    int32_t* t = (int32_t*)realloc(g->trans, (size_t)nc * 256 * 4);
    if (!t) { g->failed = 1; return -1; }
    g->trans = t;
    uint8_t* a = (uint8_t*)realloc(g->acc, (size_t)nc);
    int32_t* o = (int32_t*)realloc(g->d_off, (size_t)nc * 4);
    int32_t* l = (int32_t*)realloc(g->d_len, (size_t)nc * 4);
    if (a) g->acc = a;
    if (o) g->d_off = o;
    if (l) g->d_len = l;
    if (!a || !o || !l) { g->failed = 1; return -1; }
    g->d_cap = nc;
  }
  if (g->pool_len + (size_t)count > g->pool_cap) {
    size_t nc = g->pool_cap ? g->pool_cap * 2 : 4096;
    while (nc < g->pool_len + (size_t)count) nc *= 2;
    int32_t* q = (int32_t*)realloc(g->pool, nc * 4);
    if (!q) { g->failed = 1; return -1; }
    g->pool = q;
    g->pool_cap = nc;
  }
  int d = g->d_count++;
  g->d_off[d] = (int32_t)g->pool_len;
  g->d_len[d] = count;
  memcpy(g->pool + g->pool_len, g->tmp, (size_t)count * 4);
  g->pool_len += (size_t)count;
  for (int b = 0; b < 256; ++b) g->trans[(size_t)d * 256 + b] = -2;
  g->acc[d] = 0;
  for (int k = 0; k < count; ++k) if (g->tmp[k] == g->accept) g->acc[d] = 1;
  if ((size_t)g->d_count * 2 > g->hash_cap) {
    if (!ksg_rehash(g, g->hash_cap * 2)) { g->failed = 1; return -1; }
  } else {
    while (g->hash[at] >= 0) at = (at + 1) & (g->hash_cap - 1);
    g->hash[at] = d;
  }
  return d;
}

static int ksg_step_slow(ksg_grammar_t* g, int d, uint8_t b) {
  int count = 0;
  const int32_t* m = g->pool + g->d_off[d];
  int len = g->d_len[d];
  for (int k = 0; k < len; ++k) {
    const ksg_nstate_t* st = &g->ns[m[k]];
    if (st->next >= 0 && (g->sets[st->set][b >> 5] >> (b & 31) & 1)) g->tmp[count++] = st->next;
  }
  // tmp may hold duplicates; closure dedups via marks
  count = ksg_closure(g, count);
  int nd = ksg_intern(g, count);
  if (nd < 0 && g->failed) return -1;  // do not memoize a capacity failure
  g->trans[(size_t)d * 256 + b] = nd;
  return nd;
}

static inline int ksg_step(ksg_grammar_t* g, int d, uint8_t b) {
  if (d < 0) return -1;
  int32_t t = g->trans[(size_t)d * 256 + b];
  return t != -2 ? t : ksg_step_slow(g, d, b);
}

static inline int ksg_accepting(const ksg_grammar_t* g, int d) { return d >= 0 && g->acc[d]; }

static inline int ksg_start(const ksg_grammar_t* g) { (void)g; return 0; }

// Walks bytes from d; -1 if any byte is rejected.
static inline int ksg_walk(ksg_grammar_t* g, int d, const uint8_t* s, size_t n) {
  for (size_t k = 0; k < n && d >= 0; ++k) d = ksg_step(g, d, s[k]);
  return d;
}

static void ksg_free(ksg_grammar_t* g) {
  if (!g) return;
  for (int k = 0; k < g->node_count; ++k) {
    free(g->nodes[k]->kids);
    free(g->nodes[k]->lit);
    free(g->nodes[k]);
  }
  free(g->nodes);
  free(g->rules);
  free(g->ns);
  free(g->sets);
  free(g->trans);
  free(g->acc);
  free(g->d_off);
  free(g->d_len);
  free(g->pool);
  free(g->hash);
  free(g->stack);
  free(g->mark);
  free(g->tmp);
  free(g);
}

// Parses and builds the NFA and the DFA start state. On failure returns 0 with err filled.
static int ksg_compile(const char* text, size_t len, ksg_grammar_t** out, char* err, size_t err_size) {
  *out = NULL;
  if (err_size) err[0] = 0;
  ksg_grammar_t* g = (ksg_grammar_t*)calloc(1, sizeof(ksg_grammar_t));
  if (!g) { snprintf(err, err_size, "out of memory"); return 0; }
  ksg_parser_t p = {text, 0, len, g, err, err_size, 1};
  if (!ksg_parse(&p)) { ksg_free(g); return 0; }
  int root = -1;
  for (int r = 0; r < g->rule_count; ++r) if (strcmp(g->rules[r].name, "root") == 0) root = r;
  if (root < 0 || !g->rules[root].defined) { snprintf(err, err_size, "grammar has no root rule"); ksg_free(g); return 0; }
  int s, e;
  ksg_node_t ref = {0};
  ref.type = KSG_REF;
  ref.ref = root;
  if (!ksg_build(g, &ref, &s, &e, 0, err, err_size)) { ksg_free(g); return 0; }
  g->start_nfa = s;
  g->accept = e;
  g->stack = (int32_t*)malloc((size_t)g->n_count * 4);
  g->mark = (uint32_t*)calloc((size_t)g->n_count, 4);
  g->tmp = (int32_t*)malloc((size_t)g->n_count * 4);
  g->hash_cap = 1024;
  g->hash = (int32_t*)malloc(g->hash_cap * 4);
  if (!g->stack || !g->mark || !g->tmp || !g->hash) { snprintf(err, err_size, "out of memory"); ksg_free(g); return 0; }
  memset(g->hash, 0xff, g->hash_cap * 4);
  g->tmp[0] = s;
  int count = ksg_closure(g, 1);
  if (ksg_intern(g, count) != 0) { snprintf(err, err_size, "grammar matches nothing"); ksg_free(g); return 0; }
  // the AST is no longer needed
  for (int k = 0; k < g->node_count; ++k) {
    free(g->nodes[k]->kids);
    free(g->nodes[k]->lit);
    free(g->nodes[k]);
  }
  free(g->nodes);
  g->nodes = NULL;
  g->node_count = g->node_cap = 0;
  *out = g;
  return 1;
}

// ---------------------------------------------------------------- token selection
// Vocabulary view: decoded bytes per token, and which ids are special (never inside grammar text).
typedef struct {
  int32_t vocab;          // number of ids
  const uint8_t* bytes;   // concatenated token bytes
  const uint32_t* off;    // [vocab + 1]
  const uint8_t* special; // [vocab] 1 = special/control id
} ksg_vocab_t;

// Whether token t is allowed from DFA state d. end_id is allowed only in an accepting state.
static inline int ksg_token_ok(ksg_grammar_t* g, const ksg_vocab_t* v, int d, int32_t t, int32_t end_id) {
  if (t < 0 || t >= v->vocab) return 0;
  if (t == end_id) return ksg_accepting(g, d);
  if (v->special[t]) return 0;
  uint32_t a = v->off[t], b = v->off[t + 1];
  if (a == b) return 0;
  return ksg_walk(g, d, v->bytes + a, b - a) >= 0;
}

typedef struct { float x; int32_t id; } ksg_cand_t;

static int ksg_cand_cmp(const void* pa, const void* pb) {
  const ksg_cand_t* a = (const ksg_cand_t*)pa;
  const ksg_cand_t* b = (const ksg_cand_t*)pb;
  if (a->x != b->x) return a->x < b->x ? 1 : -1;  // descending value
  return (a->id > b->id) - (a->id < b->id);        // then lowest id
}

static inline uint64_t ksg_mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Picks a token allowed from state d using the row's logits x[0..vocab):
//   temperature <= 0: the allowed argmax (ties -> lowest id);
//   otherwise a sample from softmax(x / T) restricted to allowed tokens, then top_k / top_p applied (like a logits
//   mask followed by the usual samplers), drawn with the given 64-bit random value.
// cand is scratch of vocab entries. Returns -1 when nothing is allowed.
static int32_t ksg_select(ksg_grammar_t* g, const ksg_vocab_t* v, int d, int32_t end_id, const float* x,
                          float temperature, float top_p, int32_t top_k, uint64_t random, ksg_cand_t* cand) {
  float mx = -3.0e38f;
  for (int32_t t = 0; t < v->vocab; ++t) if (x[t] > mx) mx = x[t];
  // 1) the best allowed value: widen a window below the global max until something passes.
  const float windows[] = {2.0f, 8.0f, 24.0f, 1.0e30f};
  int32_t best = -1;
  float best_x = 0;
  for (int w = 0; w < 4 && best < 0; ++w) {
    float lo = mx - windows[w];
    float hi = w ? mx - windows[w - 1] : 3.0e38f;  // only the band not yet examined
    int n = 0;
    for (int32_t t = 0; t < v->vocab; ++t) {
      if (x[t] >= lo && (w == 0 || x[t] < hi)) { cand[n].x = x[t]; cand[n].id = t; ++n; }
    }
    qsort(cand, (size_t)n, sizeof(ksg_cand_t), ksg_cand_cmp);
    for (int k = 0; k < n; ++k) {
      if (ksg_token_ok(g, v, d, cand[k].id, end_id)) { best = cand[k].id; best_x = cand[k].x; break; }
    }
  }
  if (best < 0 || temperature <= 0.0f) return best;
  // 2) allowed tokens within 30*T of the best (exp(-30) ~ 1e-13 each: the rest of the mass is negligible).
  float lo = best_x - 30.0f * temperature;
  int n = 0;
  for (int32_t t = 0; t < v->vocab; ++t) {
    if (x[t] >= lo && ksg_token_ok(g, v, d, t, end_id)) { cand[n].x = x[t]; cand[n].id = t; ++n; }
  }
  qsort(cand, (size_t)n, sizeof(ksg_cand_t), ksg_cand_cmp);
  if (top_k > 0 && n > top_k) n = top_k;
  double sum = 0;
  for (int k = 0; k < n; ++k) sum += exp((double)(cand[k].x - best_x) / temperature);
  int keep = n;
  if (top_p > 0.0f && top_p < 1.0f) {
    double acc = 0;
    for (int k = 0; k < n; ++k) {
      acc += exp((double)(cand[k].x - best_x) / temperature) / sum;
      if (acc >= top_p) { keep = k + 1; break; }
    }
    sum = 0;
    for (int k = 0; k < keep; ++k) sum += exp((double)(cand[k].x - best_x) / temperature);
  }
  double u = (double)(ksg_mix64(random) >> 11) * (1.0 / 9007199254740992.0) * sum;
  double acc = 0;
  for (int k = 0; k < keep; ++k) {
    acc += exp((double)(cand[k].x - best_x) / temperature);
    if (u < acc) return cand[k].id;
  }
  return cand[keep - 1].id;
}

#endif  // KS_GRAMMAR_H_
