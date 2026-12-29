// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/prefix_disk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t loom_serve_text_prefix_disk_hash(uint64_t hash, const void* data,
                                          iree_host_size_t length) {
  const uint8_t* bytes = (const uint8_t*)data;
  for (iree_host_size_t i = 0; i < length; ++i) {
    hash ^= bytes[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

#if defined(_WIN32)

// Not supported on Windows: the tier stays disabled.
iree_status_t loom_serve_text_prefix_disk_create(
    iree_string_view_t service_name, uint64_t layout_fingerprint,
    iree_allocator_t host_allocator, loom_serve_text_prefix_disk_t** out_disk) {
  *out_disk = NULL;
  return iree_ok_status();
}
void loom_serve_text_prefix_disk_free(loom_serve_text_prefix_disk_t* disk) {}
iree_host_size_t loom_serve_text_prefix_disk_min_gain(
    const loom_serve_text_prefix_disk_t* disk) {
  return 0;
}
bool loom_serve_text_prefix_disk_contains(loom_serve_text_prefix_disk_t* disk,
                                          uint64_t adapter,
                                          iree_host_size_t count,
                                          const int32_t* tokens) {
  return true;
}
void loom_serve_text_prefix_disk_store(
    loom_serve_text_prefix_disk_t* disk, uint64_t adapter,
    iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_checkpoint_facts_t* facts,
    loom_runtime_snapshot_t* snapshot) {
  loom_runtime_snapshot_release(snapshot);
}
bool loom_serve_text_prefix_disk_find(loom_serve_text_prefix_disk_t* disk,
                                      uint64_t adapter, iree_host_size_t count,
                                      const int32_t* tokens,
                                      iree_host_size_t min_count,
                                      loom_serve_text_prefix_disk_match_t* out) {
  return false;
}
iree_status_t loom_serve_text_prefix_disk_load(
    loom_serve_text_prefix_disk_t* disk,
    const loom_serve_text_prefix_disk_match_t* match,
    iree_host_size_t expected_bytes, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  return iree_ok_status();
}
void loom_serve_text_prefix_disk_query_stats(
    loom_serve_text_prefix_disk_t* disk,
    loom_serve_text_prefix_disk_stats_t* out_stats) {
  memset(out_stats, 0, sizeof(*out_stats));
}

#else

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PDISK_MAGIC "LOOMPFX1"
#define PDISK_VERSION 1u
// Queued images beyond this are dropped (counted) rather than held in RAM.
#define PDISK_MAX_QUEUED 4

typedef struct pdisk_header_t {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint64_t fingerprint;
  uint64_t adapter;
  uint64_t token_count;
  uint32_t position;
  uint32_t source_position;
  uint32_t has_prediction;
  int32_t token;
  uint64_t payload_bytes;
  uint64_t tokens_hash;
  uint64_t payload_hash;
} pdisk_header_t;
_Static_assert(sizeof(pdisk_header_t) == 80, "stable file header");

typedef struct pdisk_entry_t {
  uint64_t id;
  uint64_t adapter;
  iree_host_size_t count;
  int32_t* tokens;
  uint64_t tokens_hash;
  loom_serve_text_checkpoint_facts_t facts;
  uint64_t payload_bytes;
  uint64_t file_bytes;
  uint64_t last_used;
  char* path;
} pdisk_entry_t;

typedef struct pdisk_job_t {
  struct pdisk_job_t* next;
  uint64_t adapter;
  iree_host_size_t count;
  int32_t* tokens;
  uint64_t tokens_hash;
  loom_serve_text_checkpoint_facts_t facts;
  loom_runtime_snapshot_t* snapshot;
} pdisk_job_t;

struct loom_serve_text_prefix_disk_t {
  iree_allocator_t host_allocator;
  char* directory;
  uint64_t fingerprint;
  uint64_t budget_bytes;
  iree_host_size_t min_gain;
  bool trace;
  // Held flock on <directory>/.lock: stale-directory cleanup by any other
  // service or process skips directories still in use.
  int lock_fd;
  // Guards everything below (the writer thread shares it).
  pthread_mutex_t mutex;
  pthread_cond_t wake;
  pthread_t writer;
  bool writer_started;
  bool stopping;
  pdisk_job_t* queue_head;
  pdisk_job_t** queue_tail;
  iree_host_size_t queued;
  pdisk_entry_t* entries;
  iree_host_size_t entry_count;
  iree_host_size_t entry_capacity;
  uint64_t next_id;
  loom_serve_text_prefix_disk_stats_t stats;
};

static uint64_t pdisk_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t pdisk_rotl(uint64_t x, int r) {
  return (x << r) | (x >> (64 - r));
}

// Fast word-wise integrity hash (not cryptographic): detects torn or corrupt
// files at memory speed, unlike byte-wise FNV over hundreds of MB.
static uint64_t pdisk_payload_hash(const uint8_t* data, uint64_t length) {
  const uint64_t k = UINT64_C(0x9E3779B97F4A7C15);
  uint64_t a = UINT64_C(0x243F6A8885A308D3) ^ length;
  uint64_t b = UINT64_C(0x13198A2E03707344);
  uint64_t i = 0;
  for (; i + 16 <= length; i += 16) {
    uint64_t x, y;
    memcpy(&x, data + i, 8);
    memcpy(&y, data + i + 8, 8);
    a = pdisk_rotl((a ^ x) * k, 31);
    b = pdisk_rotl((b ^ y) * k, 27);
  }
  uint64_t tail = 0;
  memcpy(&tail, data + i, (size_t)(length - i));
  a = pdisk_rotl((a ^ tail) * k, 31);
  return (a ^ pdisk_rotl(b, 17)) * k;
}

static uint64_t pdisk_tokens_hash(uint64_t adapter, iree_host_size_t count,
                                  const int32_t* tokens) {
  uint64_t hash = loom_serve_text_prefix_disk_hash(
      LOOM_SERVE_TEXT_PREFIX_DISK_HASH_SEED, &adapter, sizeof(adapter));
  return loom_serve_text_prefix_disk_hash(hash, tokens,
                                          count * sizeof(*tokens));
}

static char* pdisk_join(iree_allocator_t allocator, const char* a,
                        const char* b) {
  const size_t length = strlen(a) + 1 + strlen(b) + 1;
  char* path = NULL;
  iree_status_t status = iree_allocator_malloc(allocator, length, (void**)&path);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return NULL;
  }
  snprintf(path, length, "%s/%s", a, b);
  return path;
}

static bool pdisk_write_all(int fd, const void* data, uint64_t length) {
  const uint8_t* p = (const uint8_t*)data;
  while (length) {
    const size_t chunk = length > (1u << 30) ? (1u << 30) : (size_t)length;
    const ssize_t n = write(fd, p, chunk);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    length -= (uint64_t)n;
  }
  return true;
}

static bool pdisk_read_all(int fd, void* data, uint64_t length,
                           uint64_t offset) {
  uint8_t* p = (uint8_t*)data;
  while (length) {
    const size_t chunk = length > (1u << 30) ? (1u << 30) : (size_t)length;
    const ssize_t n = pread(fd, p, chunk, (off_t)offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    offset += (uint64_t)n;
    length -= (uint64_t)n;
  }
  return true;
}

static void pdisk_entry_free(loom_serve_text_prefix_disk_t* disk,
                             pdisk_entry_t* entry) {
  iree_allocator_free(disk->host_allocator, entry->tokens);
  iree_allocator_free(disk->host_allocator, entry->path);
  memset(entry, 0, sizeof(*entry));
}

// Mutex held. Removes entry |i| (and its file when |unlink_file|).
static void pdisk_remove_locked(loom_serve_text_prefix_disk_t* disk,
                                iree_host_size_t i, bool unlink_file) {
  pdisk_entry_t* entry = &disk->entries[i];
  if (unlink_file && entry->path) unlink(entry->path);
  disk->stats.files -= 1;
  disk->stats.bytes -= entry->file_bytes;
  pdisk_entry_free(disk, entry);
  disk->entries[i] = disk->entries[--disk->entry_count];
}

// Mutex held. Takes ownership of entry's tokens and path on success.
static bool pdisk_add_locked(loom_serve_text_prefix_disk_t* disk,
                             pdisk_entry_t* entry) {
  if (disk->entry_count == disk->entry_capacity) {
    const iree_host_size_t capacity =
        disk->entry_capacity ? disk->entry_capacity * 2 : 64;
    iree_status_t status = iree_allocator_realloc_array(
        disk->host_allocator, capacity, sizeof(*disk->entries),
        (void**)&disk->entries);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      return false;
    }
    disk->entry_capacity = capacity;
  }
  entry->id = ++disk->next_id;
  disk->entries[disk->entry_count++] = *entry;
  disk->stats.files += 1;
  disk->stats.bytes += entry->file_bytes;
  return true;
}

// Mutex held. Deletes least recently used files until within budget, keeping
// |keep_id| (the file just written).
static void pdisk_enforce_budget_locked(loom_serve_text_prefix_disk_t* disk,
                                        uint64_t keep_id) {
  while (disk->budget_bytes && disk->stats.bytes > disk->budget_bytes) {
    iree_host_size_t victim = IREE_HOST_SIZE_MAX;
    for (iree_host_size_t i = 0; i < disk->entry_count; ++i) {
      if (disk->entries[i].id == keep_id) continue;
      if (victim == IREE_HOST_SIZE_MAX ||
          disk->entries[i].last_used < disk->entries[victim].last_used) {
        victim = i;
      }
    }
    if (victim == IREE_HOST_SIZE_MAX) break;
    if (disk->trace) {
      fprintf(stderr, "PDISK evict count=%zu mb=%.1f\n",
              (size_t)disk->entries[victim].count,
              disk->entries[victim].file_bytes / 1048576.0);
    }
    pdisk_remove_locked(disk, victim, true);
    ++disk->stats.evictions;
  }
}

static void pdisk_write_job(loom_serve_text_prefix_disk_t* disk,
                            pdisk_job_t* job) {
  const uint8_t* payload = loom_runtime_snapshot_data(job->snapshot);
  const uint64_t payload_bytes = loom_runtime_snapshot_size(job->snapshot);
  pdisk_header_t header = {0};
  memcpy(header.magic, PDISK_MAGIC, 8);
  header.version = PDISK_VERSION;
  header.header_bytes = sizeof(header);
  header.fingerprint = disk->fingerprint;
  header.adapter = job->adapter;
  header.token_count = job->count;
  header.position = job->facts.position;
  header.source_position = job->facts.source_position;
  header.has_prediction = job->facts.has_prediction;
  header.token = job->facts.token;
  header.payload_bytes = payload_bytes;
  header.tokens_hash = job->tokens_hash;
  header.payload_hash = pdisk_payload_hash(payload, payload_bytes);

  char name[96];
  snprintf(name, sizeof(name), "%016llx-%016llx-%zu.pfx",
           (unsigned long long)job->adapter,
           (unsigned long long)job->tokens_hash, (size_t)job->count);
  char* path = pdisk_join(disk->host_allocator, disk->directory, name);
  char temp_name[128];
  snprintf(temp_name, sizeof(temp_name), ".%s.%d.tmp", name, (int)getpid());
  char* temp = pdisk_join(disk->host_allocator, disk->directory, temp_name);
  bool ok = path && temp;
  int fd = -1;
  if (ok) {
    fd = open(temp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    ok = fd >= 0;
  }
  ok = ok && pdisk_write_all(fd, &header, sizeof(header)) &&
       pdisk_write_all(fd, job->tokens, job->count * sizeof(*job->tokens)) &&
       pdisk_write_all(fd, payload, payload_bytes);
  if (fd >= 0) ok = (close(fd) == 0) && ok;
  // Rename is the commit point: readers see a whole file or none. A file torn
  // by power loss fails its payload hash and is discarded on load.
  ok = ok && rename(temp, path) == 0;
  if (!ok && temp) unlink(temp);
  iree_allocator_free(disk->host_allocator, temp);

  const uint64_t file_bytes =
      sizeof(header) + job->count * sizeof(*job->tokens) + payload_bytes;
  pthread_mutex_lock(&disk->mutex);
  if (ok) {
    pdisk_entry_t entry = {
        .adapter = job->adapter,
        .count = job->count,
        .tokens = job->tokens,
        .tokens_hash = job->tokens_hash,
        .facts = job->facts,
        .payload_bytes = payload_bytes,
        .file_bytes = file_bytes,
        .last_used = pdisk_now(),
        .path = path,
    };
    // A concurrent store of the same frontier renamed over the same file:
    // keep one index entry for it.
    for (iree_host_size_t i = 0; i < disk->entry_count; ++i) {
      const pdisk_entry_t* e = &disk->entries[i];
      if (e->tokens_hash == entry.tokens_hash && e->adapter == entry.adapter &&
          e->count == entry.count) {
        pdisk_remove_locked(disk, i, /*unlink_file=*/false);
        break;
      }
    }
    if (pdisk_add_locked(disk, &entry)) {
      job->tokens = NULL;
      path = NULL;
      ++disk->stats.stores;
      pdisk_enforce_budget_locked(disk, disk->next_id);
    } else {
      ok = false;
    }
  }
  if (!ok) ++disk->stats.store_failures;
  if (disk->trace) {
    fprintf(stderr, "PDISK store count=%zu mb=%.1f ok=%d files=%llu mb_total=%.1f\n",
            (size_t)job->count, file_bytes / 1048576.0, (int)ok,
            (unsigned long long)disk->stats.files,
            disk->stats.bytes / 1048576.0);
  }
  pthread_mutex_unlock(&disk->mutex);
  iree_allocator_free(disk->host_allocator, path);
}

static void pdisk_job_free(loom_serve_text_prefix_disk_t* disk,
                           pdisk_job_t* job) {
  loom_runtime_snapshot_release(job->snapshot);
  iree_allocator_free(disk->host_allocator, job->tokens);
  iree_allocator_free(disk->host_allocator, job);
}

static void* pdisk_writer_main(void* user_data) {
  loom_serve_text_prefix_disk_t* disk = user_data;
  pthread_mutex_lock(&disk->mutex);
  for (;;) {
    while (!disk->queue_head && !disk->stopping) {
      pthread_cond_wait(&disk->wake, &disk->mutex);
    }
    pdisk_job_t* job = disk->queue_head;
    if (!job) break;  // stopping with an empty queue
    disk->queue_head = job->next;
    if (!disk->queue_head) disk->queue_tail = &disk->queue_head;
    pthread_mutex_unlock(&disk->mutex);
    pdisk_write_job(disk, job);
    pthread_mutex_lock(&disk->mutex);
    --disk->queued;  // counted until written, so contains() sees it
    pthread_mutex_unlock(&disk->mutex);
    pdisk_job_free(disk, job);
    pthread_mutex_lock(&disk->mutex);
  }
  pthread_mutex_unlock(&disk->mutex);
  return NULL;
}

// Reads one file's header and tokens into an index entry. False skips it.
static bool pdisk_scan_file(loom_serve_text_prefix_disk_t* disk,
                            const char* path, pdisk_entry_t* out) {
  memset(out, 0, sizeof(*out));
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st;
  pdisk_header_t header;
  bool ok = fstat(fd, &st) == 0 &&
            pdisk_read_all(fd, &header, sizeof(header), 0) &&
            !memcmp(header.magic, PDISK_MAGIC, 8) &&
            header.version == PDISK_VERSION &&
            header.header_bytes == sizeof(header) &&
            header.fingerprint == disk->fingerprint && header.token_count &&
            header.token_count < (1u << 24) &&
            (uint64_t)st.st_size == sizeof(header) +
                                        header.token_count * sizeof(int32_t) +
                                        header.payload_bytes;
  int32_t* tokens = NULL;
  if (ok) {
    iree_status_t status = iree_allocator_malloc_array(
        disk->host_allocator, header.token_count, sizeof(*tokens),
        (void**)&tokens);
    ok = iree_status_is_ok(status);
    iree_status_ignore(status);
  }
  ok = ok && pdisk_read_all(fd, tokens, header.token_count * sizeof(*tokens),
                            sizeof(header));
  ok = ok && pdisk_tokens_hash(header.adapter, header.token_count, tokens) ==
                 header.tokens_hash;
  close(fd);
  if (!ok) {
    iree_allocator_free(disk->host_allocator, tokens);
    return false;
  }
  *out = (pdisk_entry_t){
      .adapter = header.adapter,
      .count = header.token_count,
      .tokens = tokens,
      .tokens_hash = header.tokens_hash,
      .facts = {.position = header.position,
                .source_position = header.source_position,
                .has_prediction = header.has_prediction != 0,
                .token = header.token},
      .payload_bytes = header.payload_bytes,
      .file_bytes = (uint64_t)st.st_size,
      .last_used = (uint64_t)st.st_mtim.tv_sec * 1000000000ull +
                   (uint64_t)st.st_mtim.tv_nsec,
  };
  return true;
}

static bool pdisk_has_suffix(const char* name, const char* suffix) {
  const size_t n = strlen(name), m = strlen(suffix);
  return n >= m && !strcmp(name + n - m, suffix);
}

// Removes a directory holding only our files, unless a live service holds its
// lock.
static void pdisk_remove_directory(iree_allocator_t allocator,
                                   const char* path) {
  char* lock = pdisk_join(allocator, path, ".lock");
  if (lock) {
    const int fd = open(lock, O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
      const bool in_use = flock(fd, LOCK_EX | LOCK_NB) != 0;
      close(fd);
      if (in_use) {
        iree_allocator_free(allocator, lock);
        return;
      }
    }
    unlink(lock);
    iree_allocator_free(allocator, lock);
  }
  DIR* dir = opendir(path);
  if (!dir) return;
  struct dirent* e;
  while ((e = readdir(dir))) {
    if (pdisk_has_suffix(e->d_name, ".pfx") ||
        pdisk_has_suffix(e->d_name, ".tmp")) {
      char* file = pdisk_join(allocator, path, e->d_name);
      if (file) unlink(file);
      iree_allocator_free(allocator, file);
    }
  }
  closedir(dir);
  rmdir(path);
}

static uint64_t pdisk_env_u64(const char* name, uint64_t fallback) {
  const char* value = getenv(name);
  if (!value || !value[0]) return fallback;
  char* end = NULL;
  const unsigned long long v = strtoull(value, &end, 10);
  return end && *end == 0 ? (uint64_t)v : fallback;
}

iree_status_t loom_serve_text_prefix_disk_create(
    iree_string_view_t service_name, uint64_t layout_fingerprint,
    iree_allocator_t host_allocator, loom_serve_text_prefix_disk_t** out_disk) {
  *out_disk = NULL;
  const char* root = getenv("LOOM_PREFIX_DISK_DIR");
  if (!root || !root[0]) return iree_ok_status();
  const char* tag = getenv("LOOM_PREFIX_DISK_TAG");
  if (!tag || !tag[0]) {
    fprintf(stderr,
            "[prefix_disk] LOOM_PREFIX_DISK_DIR is set but "
            "LOOM_PREFIX_DISK_TAG is not: disk tier disabled\n");
    return iree_ok_status();
  }
  // Fingerprint: the tag (package identity), the binary, the service and the
  // storage layout. Any change selects a fresh directory.
  uint64_t fingerprint = loom_serve_text_prefix_disk_hash(
      LOOM_SERVE_TEXT_PREFIX_DISK_HASH_SEED, tag, strlen(tag));
  fingerprint = loom_serve_text_prefix_disk_hash(
      fingerprint, service_name.data, service_name.size);
  fingerprint = loom_serve_text_prefix_disk_hash(
      fingerprint, &layout_fingerprint, sizeof(layout_fingerprint));
  struct stat exe;
  if (stat("/proc/self/exe", &exe) == 0) {
    const uint64_t identity[3] = {(uint64_t)exe.st_size,
                                  (uint64_t)exe.st_mtim.tv_sec,
                                  (uint64_t)exe.st_mtim.tv_nsec};
    fingerprint =
        loom_serve_text_prefix_disk_hash(fingerprint, identity, sizeof(identity));
  }

  char safe_name[64];
  iree_host_size_t n = 0;
  for (iree_host_size_t i = 0; i < service_name.size && n + 1 < sizeof(safe_name);
       ++i) {
    const char c = service_name.data[i];
    safe_name[n++] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '-' || c == '_')
                         ? c
                         : '_';
  }
  safe_name[n] = 0;
  if (!n) snprintf(safe_name, sizeof(safe_name), "text");
  char leaf[128];
  snprintf(leaf, sizeof(leaf), "%s-%016llx", safe_name,
           (unsigned long long)fingerprint);

  if (mkdir(root, 0700) != 0 && errno != EEXIST) {
    fprintf(stderr, "[prefix_disk] cannot create %s: %s: disk tier disabled\n",
            root, strerror(errno));
    return iree_ok_status();
  }
  // Directories of this service from another fingerprint are stale.
  DIR* dir = opendir(root);
  if (dir) {
    struct dirent* e;
    const size_t prefix = strlen(safe_name);
    while ((e = readdir(dir))) {
      if (!strncmp(e->d_name, safe_name, prefix) && e->d_name[prefix] == '-' &&
          strlen(e->d_name) == prefix + 17 && strcmp(e->d_name, leaf)) {
        char* stale = pdisk_join(host_allocator, root, e->d_name);
        if (stale) pdisk_remove_directory(host_allocator, stale);
        iree_allocator_free(host_allocator, stale);
      }
    }
    closedir(dir);
  }

  loom_serve_text_prefix_disk_t* disk = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*disk), (void**)&disk));
  disk->host_allocator = host_allocator;
  disk->fingerprint = fingerprint;
  disk->budget_bytes =
      pdisk_env_u64("LOOM_PREFIX_DISK_MB", 32768) * UINT64_C(1048576);
  disk->min_gain = (iree_host_size_t)pdisk_env_u64("LOOM_PREFIX_DISK_MIN_GAIN", 256);
  const char* trace = getenv("LOOM_PREFIX_DISK_TRACE");
  disk->trace = trace && trace[0] && trace[0] != '0';
  disk->queue_tail = &disk->queue_head;
  disk->directory = pdisk_join(host_allocator, root, leaf);
  if (!disk->directory ||
      (mkdir(disk->directory, 0700) != 0 && errno != EEXIST)) {
    fprintf(stderr, "[prefix_disk] cannot create %s: disk tier disabled\n",
            disk->directory ? disk->directory : root);
    iree_allocator_free(host_allocator, disk->directory);
    iree_allocator_free(host_allocator, disk);
    return iree_ok_status();
  }
  {
    char* lock = pdisk_join(host_allocator, disk->directory, ".lock");
    disk->lock_fd =
        lock ? open(lock, O_RDWR | O_CREAT | O_CLOEXEC, 0600) : -1;
    iree_allocator_free(host_allocator, lock);
    if (disk->lock_fd < 0 || flock(disk->lock_fd, LOCK_EX | LOCK_NB) != 0) {
      // Another live service owns this exact directory: never share writers.
      fprintf(stderr, "[prefix_disk] %s is in use: disk tier disabled\n",
              disk->directory);
      if (disk->lock_fd >= 0) close(disk->lock_fd);
      iree_allocator_free(host_allocator, disk->directory);
      iree_allocator_free(host_allocator, disk);
      return iree_ok_status();
    }
  }
  pthread_mutex_init(&disk->mutex, NULL);
  pthread_cond_init(&disk->wake, NULL);

  // Index existing files; drop leftovers and unreadable ones.
  dir = opendir(disk->directory);
  if (dir) {
    struct dirent* e;
    while ((e = readdir(dir))) {
      const bool pfx = pdisk_has_suffix(e->d_name, ".pfx");
      if (!pfx && !pdisk_has_suffix(e->d_name, ".tmp")) continue;
      char* path = pdisk_join(host_allocator, disk->directory, e->d_name);
      if (!path) continue;
      pdisk_entry_t entry;
      if (pfx && pdisk_scan_file(disk, path, &entry)) {
        entry.path = path;
        if (pdisk_add_locked(disk, &entry)) continue;
        pdisk_entry_free(disk, &entry);
        continue;
      }
      unlink(path);
      iree_allocator_free(host_allocator, path);
    }
    closedir(dir);
  }
  pdisk_enforce_budget_locked(disk, 0);

  if (pthread_create(&disk->writer, NULL, pdisk_writer_main, disk) == 0) {
    disk->writer_started = true;
  } else {
    fprintf(stderr, "[prefix_disk] no writer thread: stores disabled\n");
  }
  fprintf(stderr,
          "[prefix_disk] %.*s: %s (%llu files, %.1f MB, budget %llu MB)\n",
          (int)service_name.size, service_name.data, disk->directory,
          (unsigned long long)disk->stats.files, disk->stats.bytes / 1048576.0,
          (unsigned long long)(disk->budget_bytes / 1048576));
  *out_disk = disk;
  return iree_ok_status();
}

void loom_serve_text_prefix_disk_free(loom_serve_text_prefix_disk_t* disk) {
  if (!disk) return;
  if (disk->writer_started) {
    pthread_mutex_lock(&disk->mutex);
    disk->stopping = true;
    pthread_cond_signal(&disk->wake);
    pthread_mutex_unlock(&disk->mutex);
    pthread_join(disk->writer, NULL);
  }
  while (disk->queue_head) {  // only if the writer never started
    pdisk_job_t* job = disk->queue_head;
    disk->queue_head = job->next;
    pdisk_job_free(disk, job);
  }
  for (iree_host_size_t i = 0; i < disk->entry_count; ++i) {
    pdisk_entry_free(disk, &disk->entries[i]);
  }
  iree_allocator_free(disk->host_allocator, disk->entries);
  pthread_cond_destroy(&disk->wake);
  pthread_mutex_destroy(&disk->mutex);
  if (disk->lock_fd >= 0) close(disk->lock_fd);  // releases the flock
  iree_allocator_free(disk->host_allocator, disk->directory);
  iree_allocator_free(disk->host_allocator, disk);
}

iree_host_size_t loom_serve_text_prefix_disk_min_gain(
    const loom_serve_text_prefix_disk_t* disk) {
  return disk ? disk->min_gain : 0;
}

bool loom_serve_text_prefix_disk_contains(loom_serve_text_prefix_disk_t* disk,
                                          uint64_t adapter,
                                          iree_host_size_t count,
                                          const int32_t* tokens) {
  const uint64_t hash = pdisk_tokens_hash(adapter, count, tokens);
  bool found = false;
  pthread_mutex_lock(&disk->mutex);
  for (iree_host_size_t i = 0; i < disk->entry_count && !found; ++i) {
    const pdisk_entry_t* e = &disk->entries[i];
    found = e->tokens_hash == hash && e->adapter == adapter &&
            e->count == count &&
            !memcmp(e->tokens, tokens, count * sizeof(*tokens));
  }
  for (const pdisk_job_t* j = disk->queue_head; j && !found; j = j->next) {
    found = j->tokens_hash == hash && j->adapter == adapter &&
            j->count == count &&
            !memcmp(j->tokens, tokens, count * sizeof(*tokens));
  }
  pthread_mutex_unlock(&disk->mutex);
  return found;
}

void loom_serve_text_prefix_disk_store(
    loom_serve_text_prefix_disk_t* disk, uint64_t adapter,
    iree_host_size_t count, const int32_t* tokens,
    const loom_serve_text_checkpoint_facts_t* facts,
    loom_runtime_snapshot_t* snapshot) {
  pthread_mutex_lock(&disk->mutex);
  const bool full = !disk->writer_started || disk->queued >= PDISK_MAX_QUEUED;
  if (full) ++disk->stats.store_drops;
  pthread_mutex_unlock(&disk->mutex);
  pdisk_job_t* job = NULL;
  iree_status_t status = full ? iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED)
                              : iree_allocator_malloc(disk->host_allocator,
                                                      sizeof(*job), (void**)&job);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_clone(
        disk->host_allocator,
        iree_make_const_byte_span(tokens, count * sizeof(*tokens)),
        (void**)&job->tokens);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    iree_allocator_free(disk->host_allocator, job);
    loom_runtime_snapshot_release(snapshot);
    return;
  }
  job->adapter = adapter;
  job->count = count;
  job->tokens_hash = pdisk_tokens_hash(adapter, count, tokens);
  job->facts = *facts;
  job->snapshot = snapshot;
  pthread_mutex_lock(&disk->mutex);
  *disk->queue_tail = job;
  disk->queue_tail = &job->next;
  ++disk->queued;
  pthread_cond_signal(&disk->wake);
  pthread_mutex_unlock(&disk->mutex);
}

bool loom_serve_text_prefix_disk_find(loom_serve_text_prefix_disk_t* disk,
                                      uint64_t adapter, iree_host_size_t count,
                                      const int32_t* tokens,
                                      iree_host_size_t min_count,
                                      loom_serve_text_prefix_disk_match_t* out) {
  bool found = false;
  pthread_mutex_lock(&disk->mutex);
  for (iree_host_size_t i = 0; i < disk->entry_count; ++i) {
    const pdisk_entry_t* e = &disk->entries[i];
    if (e->adapter != adapter || e->count >= count || e->count <= min_count ||
        (found && e->count <= out->count) ||
        memcmp(e->tokens, tokens, e->count * sizeof(*tokens))) {
      continue;
    }
    *out = (loom_serve_text_prefix_disk_match_t){
        .id = e->id,
        .count = e->count,
        .facts = e->facts,
        .payload_bytes = e->payload_bytes};
    found = true;
  }
  pthread_mutex_unlock(&disk->mutex);
  return found;
}

iree_status_t loom_serve_text_prefix_disk_load(
    loom_serve_text_prefix_disk_t* disk,
    const loom_serve_text_prefix_disk_match_t* match,
    iree_host_size_t expected_bytes, iree_allocator_t host_allocator,
    loom_runtime_snapshot_t** out_snapshot) {
  *out_snapshot = NULL;
  char* path = NULL;
  pdisk_entry_t copy = {0};
  pthread_mutex_lock(&disk->mutex);
  for (iree_host_size_t i = 0; i < disk->entry_count; ++i) {
    if (disk->entries[i].id == match->id) {
      copy = disk->entries[i];
      iree_status_ignore(iree_allocator_clone(
          disk->host_allocator,
          iree_make_const_byte_span(copy.path, strlen(copy.path) + 1),
          (void**)&path));
      break;
    }
  }
  pthread_mutex_unlock(&disk->mutex);
  if (!path) return iree_ok_status();  // evicted meanwhile: a miss

  const iree_time_t start = iree_time_now();
  bool ok = copy.payload_bytes == expected_bytes;
  int fd = ok ? open(path, O_RDONLY | O_CLOEXEC) : -1;
  ok = ok && fd >= 0;
  pdisk_header_t header;
  ok = ok && pdisk_read_all(fd, &header, sizeof(header), 0) &&
       !memcmp(header.magic, PDISK_MAGIC, 8) &&
       header.fingerprint == disk->fingerprint &&
       header.tokens_hash == copy.tokens_hash &&
       header.payload_bytes == expected_bytes;
  loom_runtime_snapshot_t* snapshot = NULL;
  uint8_t* data = NULL;
  iree_status_t status = iree_ok_status();
  if (ok) {
#if defined(POSIX_FADV_SEQUENTIAL)
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    status = loom_runtime_snapshot_allocate(expected_bytes, host_allocator,
                                            &snapshot, &data);
    ok = iree_status_is_ok(status);
  }
  ok = ok && pdisk_read_all(fd, data, expected_bytes,
                            sizeof(header) + copy.count * sizeof(int32_t)) &&
       pdisk_payload_hash(data, expected_bytes) == header.payload_hash;
  if (fd >= 0) {
    if (ok) futimens(fd, NULL);  // recency survives restarts via mtime
    close(fd);
  }
  pthread_mutex_lock(&disk->mutex);
  for (iree_host_size_t i = 0; i < disk->entry_count; ++i) {
    if (disk->entries[i].id != match->id) continue;
    if (ok) {
      disk->entries[i].last_used = pdisk_now();
    } else if (iree_status_is_ok(status)) {
      pdisk_remove_locked(disk, i, true);  // corrupt or mismatched: discard
    }
    break;
  }
  if (ok) {
    ++disk->stats.loads;
    disk->stats.load_tokens += copy.count;
  } else {
    ++disk->stats.load_failures;
  }
  if (disk->trace || !ok) {
    fprintf(stderr, "PDISK load count=%zu mb=%.1f ms=%.1f ok=%d\n",
            (size_t)copy.count, expected_bytes / 1048576.0,
            (iree_time_now() - start) / 1e6, (int)ok);
  }
  pthread_mutex_unlock(&disk->mutex);
  iree_allocator_free(disk->host_allocator, path);
  if (!ok) {
    loom_runtime_snapshot_release(snapshot);
    return status;
  }
  *out_snapshot = snapshot;
  return iree_ok_status();
}

void loom_serve_text_prefix_disk_query_stats(
    loom_serve_text_prefix_disk_t* disk,
    loom_serve_text_prefix_disk_stats_t* out_stats) {
  pthread_mutex_lock(&disk->mutex);
  *out_stats = disk->stats;
  pthread_mutex_unlock(&disk->mutex);
}

#endif  // !_WIN32
