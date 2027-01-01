// Shared sequence-slot lifecycle tracker for HIP (ocast_v21_gdp_track_kernel) and host tests.
// Ensures:
//   1. Negative leading slot IDs (sv0 < 0) never leave primary `sid` mismatched from `slots[0]`.
//   2. A freshly prefilled sequence gets a unique non-zero `req_epoch` and can NEVER be hijacked
//      by a recycled foreign speculative sibling carrying stale `seq_routed == 1`.
//   3. Genuine sibling promotion within the SAME `req_epoch` preserves resolved policy, token
//      count, and repetition-escape history without re-routing or double-claiming `req_queue`.
#pragma once
#include "ocast_dynamic_heads.h"

#if defined(__HIPCC__) || defined(__HIP__)
#define OCAST_TRACK_INLINE __device__ __forceinline__
#else
#define OCAST_TRACK_INLINE inline
#endif

namespace ocast::v4 {

OCAST_TRACK_INLINE uint32_t next_req_epoch(uint32_t* dev_req_epoch) {
    if (!dev_req_epoch) return 1u;
    uint32_t ep = (*dev_req_epoch) + 1u;
    if (ep == 0u) ep = 1u;
    *dev_req_epoch = ep;
    return ep;
}

OCAST_TRACK_INLINE void resolve_mixed_row_range(
    int is_chunk_op,
    int32_t mixed_row_off,
    int32_t first_cu,
    int64_t total_rows,
    int32_t max_rows_buf,
    int32_t& r0,
    int32_t& r1) {
    if (is_chunk_op != 0 && mixed_row_off > 0 && first_cu == 0) {
        r0 += mixed_row_off;
        r1 += mixed_row_off;
    }
    int64_t bound = total_rows;
    if (is_chunk_op != 0 && mixed_row_off > 0) {
        // Handle both absolute cu (r1 <= T) and prefill-sliced total_rows == PT (r1 <= DT + PT).
        const int64_t shifted_bound = total_rows + static_cast<int64_t>(mixed_row_off);
        if (shifted_bound > bound) bound = shifted_bound;
    }
    if (bound > static_cast<int64_t>(max_rows_buf)) bound = static_cast<int64_t>(max_rows_buf);
    if (r0 < 0) r0 = 0;
    if (r1 > static_cast<int32_t>(bound)) r1 = static_cast<int32_t>(bound);
}

OCAST_TRACK_INLINE void resolve_seq_slots(
    const int32_t* raw_slots,
    int n_raw,
    uint32_t fallback_seq_idx,
    int32_t (&slots)[kMaxSidSlots],
    int& n_slots,
    uint32_t& sid) {
    for (int j = 0; j < kMaxSidSlots; ++j) slots[j] = -1;
    n_slots = 0;
    for (int j = 0; j < n_raw && n_slots < kMaxSidSlots; ++j) {
        const int32_t sv = raw_slots[j];
        if (sv < 0) continue;
        const int32_t sj = static_cast<int32_t>(static_cast<uint32_t>(sv) & kSeqMask);
        bool dup = false;
        for (int u = 0; u < n_slots; ++u) {
            if (slots[u] == sj) { dup = true; break; }
        }
        if (!dup) slots[n_slots++] = sj;
    }
    if (n_slots == 0) {
        slots[0] = static_cast<int32_t>(fallback_seq_idx & kSeqMask);
        n_slots = 1;
    }
    sid = static_cast<uint32_t>(slots[0]);
}

OCAST_TRACK_INLINE bool claim_pinned_slot(
    const LiveCtrlBlock* ctrl,
    uint32_t* dev_req_tail,
    uint32_t extra_pin_flags,
    uint32_t req_epoch,
    SeqResolvedPolicy& out_rp) {
    if (!ctrl || !dev_req_tail || ctrl->req_queue_mode == 0u) return false;
    const uint32_t head = ctrl->req_queue_head;
    uint32_t tail = *dev_req_tail;
    if (head <= tail) return false;
    if (head - tail > 4u) tail = head - 1u;
    const RequestPolicySlot& sl = ctrl->req_queue[tail % kReqQueueCap];
    copy_route_to_seq(sl.policy, out_rp);
    out_rp.pin_flags = kPinFlagPinned | extra_pin_flags | (sl.flags_override & 0x0FFFFFFFu);
    out_rp.req_epoch = req_epoch;
    *dev_req_tail = tail + 1u;
    return true;
}

OCAST_TRACK_INLINE void copy_rep_state(
    uint32_t src,
    uint32_t dst,
    int32_t* seq_rep_head,
    int32_t* seq_rep_len,
    int32_t* seq_rep_streak,
    float* seq_ring) {
    if (src == dst) return;
    seq_rep_head[dst] = seq_rep_head[src];
    seq_rep_len[dst] = seq_rep_len[src];
    seq_rep_streak[dst] = seq_rep_streak[src];
    if (seq_ring) {
        const size_t n_floats = static_cast<size_t>(kRingDepth) * kSketchDim;
        const float* sptr = seq_ring + static_cast<size_t>(src) * n_floats;
        float* dptr = seq_ring + static_cast<size_t>(dst) * n_floats;
        for (size_t i = 0; i < n_floats; ++i) dptr[i] = sptr[i];
    }
}

OCAST_TRACK_INLINE bool track_prefill_sequence(
    const int32_t (&slots)[kMaxSidSlots],
    int n_slots,
    uint32_t sid,
    int32_t has_init,
    int32_t* seq_gen_tok,
    int32_t* seq_rep_head,
    int32_t* seq_rep_len,
    int32_t* seq_rep_streak,
    int32_t* seq_routed,
    SeqResolvedPolicy* seq_pol,
    const LiveCtrlBlock* ctrl,
    uint32_t* dev_req_tail,
    uint32_t* dev_req_epoch) {
    const bool is_new_prefill = (has_init == 0) || ((seq_pol[sid].pin_flags & kPinFlagPrefillFresh) == 0u);
    uint32_t epoch = is_new_prefill ? next_req_epoch(dev_req_epoch) : seq_pol[sid].req_epoch;
    if (epoch == 0u) epoch = next_req_epoch(dev_req_epoch);

    SeqResolvedPolicy pinned_rp{};
    const bool claimed_pin = is_new_prefill &&
        claim_pinned_slot(ctrl, dev_req_tail, kPinFlagPrefillFresh, epoch, pinned_rp);

    for (int u = 0; u < n_slots; ++u) {
        const uint32_t sj = static_cast<uint32_t>(slots[u]);
        seq_gen_tok[sj] = 0;
        seq_rep_head[sj] = 0;
        seq_rep_len[sj] = 0;
        seq_rep_streak[sj] = 0;
        seq_routed[sj] = 0;
        if (claimed_pin) {
            seq_pol[sj] = pinned_rp;
        } else if (is_new_prefill) {
            seq_pol[sj] = SeqResolvedPolicy{};
            seq_pol[sj].pin_flags = kPinFlagPrefillFresh;
            seq_pol[sj].req_epoch = epoch;
        } else {
            seq_pol[sj] = seq_pol[sid];
            seq_pol[sj].req_epoch = epoch;
        }
    }
    return claimed_pin;
}

struct DecodeTrackResult {
    bool need_route;
    bool claimed_late;
    int32_t prev_base;
};

OCAST_TRACK_INLINE DecodeTrackResult track_decode_sequence(
    const int32_t (&slots)[kMaxSidSlots],
    int n_slots,
    uint32_t sid,
    int32_t* seq_gen_tok,
    int32_t* seq_rep_head,
    int32_t* seq_rep_len,
    int32_t* seq_rep_streak,
    float* seq_ring,
    int32_t* seq_routed,
    SeqResolvedPolicy* seq_pol,
    const LiveCtrlBlock* ctrl,
    uint32_t* dev_req_tail,
    uint32_t* dev_req_epoch) {
    DecodeTrackResult res{false, false, 0};

    const bool primary_fresh = (seq_pol[sid].pin_flags & kPinFlagPrefillFresh) != 0u;
    const uint32_t primary_epoch = seq_pol[sid].req_epoch;

    // 1. Only primary slot `sid` (or a same-epoch routed sibling when `sid` is NOT freshly prefilled)
    //    can supply an already-routed policy. A foreign recycled sibling with a different epoch can
    //    never hijack a fresh prefill.
    int32_t src_routed_sid = -1;
    if (seq_routed[sid] != 0 && !primary_fresh) {
        src_routed_sid = static_cast<int32_t>(sid);
        if (primary_epoch != 0u) {
            for (int u = 1; u < n_slots; ++u) {
                const uint32_t sj = static_cast<uint32_t>(slots[u]);
                if (seq_routed[sj] != 0 && seq_pol[sj].req_epoch == primary_epoch &&
                    (seq_gen_tok[sj] > seq_gen_tok[static_cast<uint32_t>(src_routed_sid)] ||
                     seq_rep_len[sj] > seq_rep_len[static_cast<uint32_t>(src_routed_sid)])) {
                    src_routed_sid = static_cast<int32_t>(sj);
                }
            }
        }
    } else if (!primary_fresh && primary_epoch != 0u) {
        for (int u = 1; u < n_slots; ++u) {
            const uint32_t sj = static_cast<uint32_t>(slots[u]);
            if (seq_routed[sj] != 0 && seq_pol[sj].req_epoch == primary_epoch) {
                src_routed_sid = static_cast<int32_t>(sj);
                break;
            }
        }
    }

    res.need_route = (src_routed_sid < 0);
    if (!res.need_route) {
        const uint32_t src = static_cast<uint32_t>(src_routed_sid);
        const SeqResolvedPolicy src_pol = seq_pol[src];
        const int32_t src_gen = seq_gen_tok[src];
        res.prev_base = src_gen;
        for (int u = 0; u < n_slots; ++u) {
            const uint32_t sj = static_cast<uint32_t>(slots[u]);
            if (sj == src) continue;
            const bool need_rep_sync = (seq_routed[sj] == 0) ||
                (seq_pol[sj].req_epoch != src_pol.req_epoch) ||
                (seq_rep_len[sj] != seq_rep_len[src]) ||
                (seq_rep_head[sj] != seq_rep_head[src]);
            seq_routed[sj] = 1;
            seq_pol[sj] = src_pol;
            seq_gen_tok[sj] = src_gen;
            if (need_rep_sync) {
                copy_rep_state(src, sj, seq_rep_head, seq_rep_len, seq_rep_streak, seq_ring);
            }
        }
    } else {
        uint32_t epoch = seq_pol[sid].req_epoch;
        if (epoch == 0u) epoch = next_req_epoch(dev_req_epoch);
        SeqResolvedPolicy base_pol = seq_pol[sid];
        base_pol.req_epoch = epoch;
        if ((base_pol.pin_flags & kPinFlagPinned) == 0u) {
            SeqResolvedPolicy late_rp{};
            if (claim_pinned_slot(ctrl, dev_req_tail, 0u, epoch, late_rp)) {
                base_pol = late_rp;
                res.claimed_late = true;
            }
        }
        // Keep seq_routed=0 and kPinFlagPrefillFresh until L22 route_prompt_kernel actually
        // commits routing (in case decode step 1 falls on a mixed step where L22 is unfused).
        res.prev_base = seq_gen_tok[sid];
        if (res.prev_base > 0) {
            base_pol.route_diag_flags |= kRouteDiagDeferredStep;
        }
        for (int u = 0; u < n_slots; ++u) {
            const uint32_t sj = static_cast<uint32_t>(slots[u]);
            seq_routed[sj] = 0;
            seq_pol[sj] = base_pol;
            seq_gen_tok[sj] = res.prev_base;
            if (res.prev_base == 0) {
                seq_rep_head[sj] = 0;
                seq_rep_len[sj] = 0;
                seq_rep_streak[sj] = 0;
            }
        }
    }
    return res;
}

OCAST_TRACK_INLINE void commit_prompt_route(
    const int32_t* row_sids_ptr,
    uint32_t fallback_sid,
    SeqResolvedPolicy& rp,
    int32_t* seq_routed,
    SeqResolvedPolicy* seq_pol) {
    rp.pin_flags &= ~kPinFlagPrefillFresh;
    bool wrote_any = false;
    if (row_sids_ptr) {
        for (int j = 0; j < kMaxSidSlots; ++j) {
            const int32_t sj = row_sids_ptr[j];
            if (sj >= 0 && sj < static_cast<int32_t>(kSeqTableSz)) {
                seq_pol[sj] = rp;
                seq_routed[sj] = 1;
                wrote_any = true;
            }
        }
    }
    if (!wrote_any) {
        const uint32_t sid = fallback_sid & kSeqMask;
        seq_pol[sid] = rp;
        seq_routed[sid] = 1;
    }
}

OCAST_TRACK_INLINE bool should_trigger_mid_decode(
    bool allow_mid_decode,
    int32_t prev_base,
    int32_t base,
    int32_t off,
    int32_t d_stride) {
    // Per Radiance scheduler.cpp (e.n_accepted = prev step committed count), row off == 0
    // at g == base is the guaranteed-committed token; off > 0 are speculative drafts whose
    // acceptance is unknown. Triggering strictly on off == 0 with (base / d_stride) > (prev_base / d_stride)
    // guarantees monotonic stride crossings (a stride boundary can never fire twice).
    return allow_mid_decode && off == 0 && d_stride > 0 &&
           base > 1 && ((base / d_stride) > (prev_base / d_stride));
}

} // namespace ocast::v4
#undef OCAST_TRACK_INLINE
