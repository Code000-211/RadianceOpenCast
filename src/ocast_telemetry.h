/* ocast_telemetry.h -- Zero-sync POD telemetry & TP-safe judge-pinning ring shared by Host, HIP,
 * and the embedded Multi-Stream TTC Gateway.
 *
 * Kept pure C/C++ POD (<stdint.h> only) so it compiles identically in `.hip` device code,
 * `opencast_host.cpp`, and `ocast_ttc_gateway.cpp`.
 */
#pragma once

#include <stdint.h>

#define OPENCAST_ROUTE_RING_CAP 64
#define OPENCAST_MAX_TP_RANKS   16
#define OPENCAST_PID_HIST_CAP   65
#define OPENCAST_MAX_ROUTES     16

/* Structural Guard & 4-Bit Turn-Context Flags latched per slot via RouteTelemetryShared. */
#define OCAST_GUARD_HAS_TOOLS        (1u << 0)  /* request declares tool/function definitions */
#define OCAST_GUARD_HAS_GRAMMAR      (1u << 1)  /* active grammar / json_schema / json_object */
#define OCAST_GUARD_TURN_MULTI       (1u << 2)  /* multi-turn chat (>1 user/assistant message) */
#define OCAST_GUARD_TURN_TOOL_RESULT (1u << 3)  /* chat history contains role=="tool" result */
#define OCAST_GUARD_TURN_TOOL_ERROR  (1u << 4)  /* latest tool result indicates an error/exception */
#define OCAST_GUARD_TURN_BOUNDARY    (1u << 5)  /* user turn boundary */
#define OCAST_GUARD_FORCE_CLOSE_HINT (1u << 6)  /* turn-adaptive think-exit acceleration hint */

namespace ocast {

struct RouteTelemetryEvent {
    uint32_t seq;          /* 1-based monotonic commit stamp; written last with release semantics */
    int32_t  slot;         /* scheduler slot [0..max_slots) */
    int32_t  batch_rows;   /* batch rows in prefill launch */
    int32_t  route;        /* latched primary/answer route index [0..n_routes) or -1 on abstain */
    int32_t  think_route;  /* latched thinking-phase route index [0..n_routes) or -1 on abstain */
    int32_t  forced;       /* 1 if pinned via RequestTicket/JudgePinTicket, 0 if natural router */
    uint32_t guard_flags;  /* latched OCAST_GUARD_* bitmask for this slot */
    int32_t  blend_route2; /* v6.5 secondary soft-blend route index [0..n_routes) or -1 */
    uint16_t blend_w2_q;   /* v6.5 secondary soft-blend weight in permille [0..1000] */
    uint16_t difficulty_q; /* v6.5 predicted reasoning difficulty in permille [0..1000] */
};

struct RouteTelemetryShared {
    uint32_t            write_cursor;
    uint32_t            judge_req_seq;
    uint32_t            judge_ack_seq[OPENCAST_MAX_TP_RANKS];
    int32_t             judge_forced_route;
    int32_t             judge_forced_think_route;
    int32_t             judge_skip_answer;
    uint32_t            judge_guard_flags;
    RouteTelemetryEvent ring[OPENCAST_ROUTE_RING_CAP];
};

/* Active process-wide telemetry block (points to hipHostMallocMapped memory when HIP device
 * bundle 0 is active, or to static host memory otherwise). */
RouteTelemetryShared* active_route_telemetry();
void                  set_active_route_telemetry(RouteTelemetryShared* ptr);
void                  reset_route_telemetry(RouteTelemetryShared* ptr);

uint32_t telemetry_snapshot_cursor();
bool     telemetry_read_after(uint32_t prev_cursor, RouteTelemetryEvent* out_ev);
uint32_t telemetry_arm_request_ticket(int32_t forced_route, bool skip_answer,
                                      uint32_t guard_flags = 0,
                                      int32_t forced_think_route = -1);
uint32_t telemetry_arm_judge_pin(int32_t forced_route, bool skip_answer);
void     telemetry_disarm_judge_pin(uint32_t armed_seq);

}  /* namespace ocast */
