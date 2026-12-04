/* Yaz0 + U8 archive reader. See include/mkw_arc.h. */
#include "mkw_arc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define U8_MAGIC 0x55AA382Du
#define ARC_MAX_BYTES (64u * 1024u * 1024u)

int mk_read_file(const char *path, uint8_t **out, uint32_t *n) {
    FILE *f;
    long sz;
    uint8_t *buf;
    if (!path || !out || !n) return -1;
    f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    sz = ftell(f);
    if (sz < 0 || (unsigned long)sz > ARC_MAX_BYTES) {
        fclose(f);
        return -1;
    }
    rewind(f);
    buf = (uint8_t *)malloc(sz ? (size_t)sz : 1);
    if (!buf) {
        fclose(f);
        return -1;
    }
    if (sz && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out = buf;
    *n = (uint32_t)sz;
    return 0;
}

int mk_yaz0_decode(const uint8_t *src, uint32_t src_n, uint8_t **out, uint32_t *out_n) {
    uint32_t dsz, s, d;
    int bitsleft;
    uint8_t group, *dst;
    if (!src || src_n < 16) return -1;
    /* .rkg ghosts use Yaz1, .szs uses Yaz0. Same bitstream. */
    if (memcmp(src, "Yaz0", 4) != 0 && memcmp(src, "Yaz1", 4) != 0) return -1;
    dsz = mk_be32(src + 4);
    if (dsz == 0 || dsz > ARC_MAX_BYTES) return -1;
    dst = (uint8_t *)malloc(dsz);
    if (!dst) return -1;
    s = 16;
    d = 0;
    group = 0;
    bitsleft = 0;
    while (d < dsz) {
        if (bitsleft == 0) {
            if (s >= src_n) goto fail;
            group = src[s++];
            bitsleft = 8;
        }
        bitsleft--;
        if (group & 0x80u) {
            if (s >= src_n) goto fail;
            dst[d++] = src[s++];
        } else {
            uint8_t b0, b1;
            uint32_t dist, len, i;
            if (s + 1 >= src_n) goto fail;
            b0 = src[s++];
            b1 = src[s++];
            dist = ((uint32_t)(b0 & 0x0Fu) << 8 | b1) + 1;
            len = (uint32_t)(b0 >> 4);
            if (len == 0) {
                if (s >= src_n) goto fail;
                len = (uint32_t)src[s++] + 0x12u;
            } else {
                len += 2;
            }
            if (dist > d) goto fail;
            for (i = 0; i < len; i++) {
                if (d >= dsz) goto fail;
                dst[d] = dst[d - dist];
                d++;
            }
        }
        group = (uint8_t)(group << 1);
    }
    *out = dst;
    *out_n = dsz;
    return 0;
fail:
    free(dst);
    return -1;
}

int mk_u8_find(const uint8_t *arc, uint32_t n, const char *name, const uint8_t **data, uint32_t *size) {
    uint32_t root, nnodes, str_off, i;
    if (!arc || n < 0x20 || !name || !data || !size) return -1;
    if (mk_be32(arc) != U8_MAGIC) return -1;
    root = mk_be32(arc + 4);
    if (root + 12 > n) return -1;
    nnodes = mk_be32(arc + root + 8);
    if (nnodes == 0 || nnodes > 100000u) return -1;
    if (root + 12u * nnodes > n) return -1;
    str_off = root + 12u * nnodes;
    for (i = 1; i < nnodes; i++) {
        const uint8_t *nd = arc + root + 12u * i;
        uint32_t w0 = mk_be32(nd);
        uint32_t noff = w0 & 0x00FFFFFFu;
        uint32_t doff, dsz;
        if ((w0 >> 24) != 0) continue; /* directory */
        if (str_off + noff >= n) continue;
        if (strcmp((const char *)(arc + str_off + noff), name) != 0) continue;
        doff = mk_be32(nd + 4);
        dsz = mk_be32(nd + 8);
        if (doff > n || dsz > n - doff) return -1;
        *data = arc + doff;
        *size = dsz;
        return 0;
    }
    return -1;
}

int mk_szs_load(const char *path, uint8_t **u8data, uint32_t *n) {
    uint8_t *raw = NULL;
    uint32_t raw_n = 0;
    if (mk_read_file(path, &raw, &raw_n) != 0) return -1;
    if (raw_n >= 4 && memcmp(raw, "Yaz0", 4) == 0) {
        uint8_t *dec = NULL;
        uint32_t dec_n = 0;
        int rc = mk_yaz0_decode(raw, raw_n, &dec, &dec_n);
        free(raw);
        if (rc != 0) return -1;
        *u8data = dec;
        *n = dec_n;
        return 0;
    }
    if (raw_n >= 4 && mk_be32(raw) == U8_MAGIC) {
        *u8data = raw;
        *n = raw_n;
        return 0;
    }
    free(raw);
    return -1;
}
