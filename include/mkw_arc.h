/* Yaz0 decompression and U8 archive lookup for .szs course archives.
 * Host-only loader code. No Nintendo data is bundled; callers pass paths to
 * files dumped from their own disc. */
#ifndef MKW_ARC_H
#define MKW_ARC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t mk_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

/* Read a whole file (max 64 MiB). 0 = ok. Caller frees *out. */
int mk_read_file(const char *path, uint8_t **out, uint32_t *n);

/* Yaz0/Yaz1 -> uncompressed. 0 = ok. Caller frees *out. */
int mk_yaz0_decode(const uint8_t *src, uint32_t src_n, uint8_t **out, uint32_t *out_n);

/* Find a file node by basename in a U8 archive. Output pointers alias `arc`. */
int mk_u8_find(const uint8_t *arc, uint32_t n, const char *name, const uint8_t **data, uint32_t *size);

/* Load an .szs (Yaz0-compressed U8 or raw U8). 0 = ok. Caller frees *u8data. */
int mk_szs_load(const char *path, uint8_t **u8data, uint32_t *n);

#ifdef __cplusplus
}
#endif
#endif /* MKW_ARC_H */
