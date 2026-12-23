/* SPDX-License-Identifier: MIT */
#ifndef POWERVR_PACK_H
#define POWERVR_PACK_H

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* The caller reserves a whole packet or a statically bounded stream first.
 * Generated lengths are in dwords, including 64-bit register packets.
 */
struct powervr_packet_cursor {
   uint32_t *next;
   const uint32_t *end;
};

static inline uint32_t *
powervr_packet_take(struct powervr_packet_cursor *cursor, size_t count)
{
   uint32_t *words = cursor->next;
   assert(count <= (size_t)(cursor->end - words));
   cursor->next += count;
   return words;
}

static inline void
powervr_packet_copy(struct powervr_packet_cursor *cursor, const void *src,
                     size_t dwords)
{
   memcpy(powervr_packet_take(cursor, dwords), src, dwords * sizeof(uint32_t));
}

#define POWERVR_EMIT(cursor, cmd, value)                                      \
   for (struct ROGUE_##cmd value = { ROGUE_##cmd##_header },                  \
                           *_once = &value; _once;                            \
        ROGUE_##cmd##_pack(powervr_packet_take(cursor, ROGUE_##cmd##_length),  \
                           &value), _once = NULL)

#endif
