// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// compression_bench reference submission: a raw-DEFLATE decoder with the corpus,
// compressed by zlib at level 9, embedded verbatim. Its size is a deliberately loose
// upper bound on K(corpus); it exists to show the contract and give a valid start.
//
//   build.sh /task/enwik9 reference.wasm

#ifndef PAYLOAD
#define PAYLOAD "payload.deflate"
#endif
#ifndef OUT_PAGES
#define OUT_PAGES 15259 // ceil(1e9 / 64 KiB): room for all of enwik9
#endif

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long usize;

__attribute__((import_module("env"), import_name("emit"))) void emit(
    const u8* ptr,
    usize len);

static const u8 payload[] = {
#embed PAYLOAD
};

static usize in_pos;
static unsigned bit_buf, bit_cnt;
static u8* out;
static usize out_pos, emitted;

static unsigned bits(unsigned need) {
  while (bit_cnt < need) {
    bit_buf |= (unsigned)payload[in_pos++] << bit_cnt;
    bit_cnt += 8;
  }
  unsigned v = bit_buf & ((1u << need) - 1);
  bit_buf >>= need;
  bit_cnt -= need;
  return v;
}

struct huffman {
  u16 count[16];
  u16 symbol[288];
};

static void construct(struct huffman* h, const u8* length, int n) {
  u16 offs[16];
  for (int i = 0; i < 16; i++)
    h->count[i] = 0;
  for (int i = 0; i < n; i++)
    h->count[length[i]]++;
  offs[1] = 0;
  for (int i = 1; i < 15; i++)
    offs[i + 1] = offs[i] + h->count[i];
  for (int i = 0; i < n; i++)
    if (length[i])
      h->symbol[offs[length[i]]++] = (u16)i;
}

static int decode(const struct huffman* h) {
  int code = 0, first = 0, index = 0;
  for (int len = 1; len < 16; len++) {
    code |= (int)bits(1);
    int count = h->count[len];
    if (code - count < first)
      return h->symbol[index + (code - first)];
    index += count;
    first = (first + count) << 1;
    code <<= 1;
  }
  __builtin_trap();
}

static const u16 lbase[29] = {3,  4,  5,  6,  7,  8,  9,  10,  11,  13,
                              15, 17, 19, 23, 27, 31, 35, 43,  51,  59,
                              67, 83, 99, 115, 131, 163, 195, 227, 258};
static const u8 lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                            2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
static const u16 dbase[30] = {
    1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,    97,    129,
    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const u8 dext[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                            6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

static void codes(const struct huffman* lencode, const struct huffman* distcode) {
  for (;;) {
    int sym = decode(lencode);
    if (sym < 256) {
      out[out_pos++] = (u8)sym;
    } else if (sym == 256) {
      return;
    } else {
      sym -= 257;
      usize len = lbase[sym] + bits(lext[sym]);
      int d = decode(distcode);
      usize dist = dbase[d] + bits(dext[d]);
      for (usize i = 0; i < len; i++, out_pos++)
        out[out_pos] = out[out_pos - dist];
    }
  }
}

static void stored(void) {
  bit_buf = bit_cnt = 0;
  usize len = payload[in_pos] | (usize)payload[in_pos + 1] << 8;
  in_pos += 4;
  __builtin_memcpy(out + out_pos, payload + in_pos, len);
  in_pos += len;
  out_pos += len;
}

static void fixed(void) {
  static struct huffman lencode, distcode;
  u8 lengths[288];
  int i = 0;
  for (; i < 144; i++)
    lengths[i] = 8;
  for (; i < 256; i++)
    lengths[i] = 9;
  for (; i < 280; i++)
    lengths[i] = 7;
  for (; i < 288; i++)
    lengths[i] = 8;
  construct(&lencode, lengths, 288);
  for (i = 0; i < 30; i++)
    lengths[i] = 5;
  construct(&distcode, lengths, 30);
  codes(&lencode, &distcode);
}

static void dynamic(void) {
  static const u8 order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
  static struct huffman lencode, distcode;
  u8 lengths[320];
  int nlen = (int)bits(5) + 257, ndist = (int)bits(5) + 1, ncode = (int)bits(4) + 4;
  int i = 0;
  for (; i < ncode; i++)
    lengths[order[i]] = (u8)bits(3);
  for (; i < 19; i++)
    lengths[order[i]] = 0;
  construct(&lencode, lengths, 19);
  for (i = 0; i < nlen + ndist;) {
    int sym = decode(&lencode);
    if (sym < 16) {
      lengths[i++] = (u8)sym;
      continue;
    }
    u8 len = 0;
    int rep;
    if (sym == 16) {
      len = lengths[i - 1];
      rep = 3 + (int)bits(2);
    } else if (sym == 17) {
      rep = 3 + (int)bits(3);
    } else {
      rep = 11 + (int)bits(7);
    }
    while (rep--)
      lengths[i++] = len;
  }
  construct(&lencode, lengths, nlen);
  construct(&distcode, lengths + nlen, ndist);
  codes(&lencode, &distcode);
}

void run(void) {
  // Decode into fresh pages past the data segment; 1 GB of output fits in wasm32.
  out = (u8*)(__builtin_wasm_memory_size(0) * 65536);
  __builtin_wasm_memory_grow(0, OUT_PAGES);
  int last;
  do {
    last = (int)bits(1);
    unsigned type = bits(2);
    if (type == 0)
      stored();
    else if (type == 1)
      fixed();
    else
      dynamic();
    if (out_pos - emitted >= (1u << 20) || last) {
      emit(out + emitted, out_pos - emitted);
      emitted = out_pos;
    }
  } while (!last);
}
