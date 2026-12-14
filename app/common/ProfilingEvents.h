#ifndef PROFILINGEVENTS_20261210_H
#define PROFILINGEVENTS_20261210_H

#include "common/PetscUtil.h"

#include <petsclog.h>
#include <petscsys.h>

#include <cstdint>

/*
 * PETSc log stages and events used to profile SEAS runs: enabled by the PETSc option
 * -tandem_profile (tandem.cpp), viewed with -log_view. Without -tandem_profile nothing is
 * registered, every stage and event call below does nothing, and the counters are not reported.
 *
 * Stages
 *   Setup          operator construction (incl. the discrete Green's function precomputation in
 *                  QDGreen mode), time-solver construction, initial condition, static output
 *   Time stepping  everything inside ts.solve()
 *
 * Events (non-overlapping inside one RHS evaluation, children of PETSc's TSFunctionEval)
 *   QDGGhostUpd     fault-state ghost exchange in SeasQDDiscreteGreenOperator::update_traction
 *   QDGPackSlip     copy of the slip blocks of the state into S_ (incl. VecAssembly)
 *   QDGMatMult      MatMult(G, S)                 (wraps PETSc's MatMult event)
 *   QDGBndAXPY      traction += t * g_boundary    (wraps PETSc's VecAXPY event)
 *   FricNodeLoop    rate-and-state node loop (slip-rate root find + state rhs)
 *   FricMomentRate  moment-rate computation after the node loop
 * Other events
 *   GFAssemble      loop over all Green's function columns (one linear solve each)
 *   GFBoundary      boundary (Dirichlet) Green's function
 *   SEASMonitor     tandem's monitor callback (writers)
 *   TSStepPrint     tandem's per-step "Step n: t = ..., dt = ..." print
 *
 * Counters (per rank; reported in the summary at the end of the run)
 *   rsf_solves          slip-rate root finds with eta > 0 and sn > 0 (calls of zeroIn's caller)
 *   rsf_residual_evals  evaluations of the root-finder residual F(V)
 * They count every call, including those from the initial condition and from output. They count
 * always (one integer add next to pow/exp/asinh); only the report depends on -tandem_profile.
 */

namespace tndm::prof {

inline bool registered = false;

inline PetscLogStage stage_setup = -1;
inline PetscLogStage stage_time_stepping = -1;

inline PetscLogEvent ev_gf_assemble = -1;
inline PetscLogEvent ev_gf_boundary = -1;
inline PetscLogEvent ev_qdg_ghost_update = -1;
inline PetscLogEvent ev_qdg_pack_slip = -1;
inline PetscLogEvent ev_qdg_matmult = -1;
inline PetscLogEvent ev_qdg_bnd_axpy = -1;
inline PetscLogEvent ev_fric_node_loop = -1;
inline PetscLogEvent ev_fric_moment_rate = -1;
inline PetscLogEvent ev_seas_monitor = -1;
inline PetscLogEvent ev_ts_step_print = -1;

inline std::uint64_t rsf_solves = 0;
inline std::uint64_t rsf_residual_evals = 0;

/** Register all stages and events. Call once, right after PetscInitialize, on all ranks (tandem.cpp
 * does it if -tandem_profile is set). */
inline PetscErrorCode register_events() {
    if (registered) {
        return PETSC_SUCCESS;
    }
    PetscClassId cid;
    CHKERRQ(PetscClassIdRegister("tandem", &cid));
    CHKERRQ(PetscLogStageRegister("Setup", &stage_setup));
    CHKERRQ(PetscLogStageRegister("Time stepping", &stage_time_stepping));
    CHKERRQ(PetscLogEventRegister("GFAssemble", cid, &ev_gf_assemble));
    CHKERRQ(PetscLogEventRegister("GFBoundary", cid, &ev_gf_boundary));
    CHKERRQ(PetscLogEventRegister("QDGGhostUpd", cid, &ev_qdg_ghost_update));
    CHKERRQ(PetscLogEventRegister("QDGPackSlip", cid, &ev_qdg_pack_slip));
    CHKERRQ(PetscLogEventRegister("QDGMatMult", cid, &ev_qdg_matmult));
    CHKERRQ(PetscLogEventRegister("QDGBndAXPY", cid, &ev_qdg_bnd_axpy));
    CHKERRQ(PetscLogEventRegister("FricNodeLoop", cid, &ev_fric_node_loop));
    CHKERRQ(PetscLogEventRegister("FricMomentRate", cid, &ev_fric_moment_rate));
    CHKERRQ(PetscLogEventRegister("SEASMonitor", cid, &ev_seas_monitor));
    CHKERRQ(PetscLogEventRegister("TSStepPrint", cid, &ev_ts_step_print));
    registered = true;
    return PETSC_SUCCESS;
}

inline void stage_push(PetscLogStage stage) {
    if (registered) {
        CHKERRTHROW(PetscLogStagePush(stage));
    }
}

inline void stage_pop() {
    if (registered) {
        CHKERRTHROW(PetscLogStagePop());
    }
}

/** Logs a PETSc event for the lifetime of the object. Does nothing if events are not registered. */
class ScopedEvent {
public:
    explicit ScopedEvent(PetscLogEvent event) : event_(event) {
        if (registered) {
            CHKERRTHROW(PetscLogEventBegin(event_, 0, 0, 0, 0));
        }
    }
    ~ScopedEvent() {
        if (registered) {
            (void)PetscLogEventEnd(event_, 0, 0, 0, 0);
        }
    }
    ScopedEvent(ScopedEvent const&) = delete;
    ScopedEvent& operator=(ScopedEvent const&) = delete;

private:
    PetscLogEvent event_;
};

} // namespace tndm::prof

#endif // PROFILINGEVENTS_20261210_H
