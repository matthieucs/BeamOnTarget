# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
EM mode on an NVIDIA GPU (NVIDIA Warp): fields, reactions and geometry in one kernel.

Optional: enable with "EM_GPU_ENGINE": true (off by default; the standard EM
engine is unchanged and stays the default). One GPU thread follows one
particle for its whole life:

1. samples it from its beamlet (GaussianTwissBeam, as in engine_gpu.py);
2. at every step: time step with the same jitter and optional limits as the
   other engines (fine-step region, gyro-orbit, deflection, reaction
   probability; fields at the step start), non-relativistic Boris push
   (kick-drift, or drift-kick-drift with the fields at mid-step), bounding box,
   reaction drawn at the end of the step (exponential event time, at most
   one per step, step cut at the reaction point, new charge), then the
   step's straight segment is checked against the mesh BVH;
3. at the first hit, adds 1/2 m v^2 * I / max(|q|,1) * deposition fraction
   to that triangle's total for the charge state of that step (float64
   atomics), and stops. The deposition fraction comes from a float64 table
   over 0 .. 2 x the highest source energy (em_fraction_model); hits outside
   it are counted and reported with a WARNING.

Nothing per particle is stored or copied back (unless records are on, see
below); positions and velocities are double precision, the mesh query single
precision (as in Embree).

Records (only when an object has save_impact_data, or is a pass-through
diagnostic object; otherwise the original kernel runs, unchanged): a second
kernel variant writes, for particles ending on a save_impact_data object, and
for every crossing of a pass-through object (which then neither stops the
particle nor receives power), one record: particle, face, charge state during
the step, position (on the step's straight chord), unit direction and kinetic
energy from the velocity at the end of the step (as the standard engine's
impact records). Records go to a fixed-size device buffer; per object a
uniform random sample of at most max_impact_records is kept (RecordSampler).
Full paths of hits (save_paths_of_hits): after the run, the recorded
particles of the object are traced again by a third variant that writes every
step (replay_paths); the counter-based random streams make the replay exact.

The physics is the same as engine.run_simulation_em_track_then_bvh, read
from tables (em_tables.py).
Random streams differ, so results agree within Monte Carlo noise. Random
numbers are counter-based (engine_gpu.define_rng): one stream per global
particle index, from one 64-bit run seed drawn from numpy's global generator.

Limits shared with the other engines: each step is checked against the mesh
as a straight chord from its start to its end (with long, strongly bent
steps a grazing hit on an edge can differ by the chord's sag, about
L * angle / 8); and the step limits use the field at the step start (see
config.py, EM_MAX_DEFLECTION_PER_STEP_DEG).

The standard EM engine runs instead, with a WARNING, when the GPU or Warp is
missing, sources are not GaussianTwissBeam, a field or reaction model has no table form (e.g. 3D grid field files), or anything fails
on the GPU (compilation, GPU memory, a driver reset). Trajectory export comes
from a small separate sample, selected as the standard engine selects it and
traced by the standard engine.
"""
import contextlib
import copy
import io
import math
import time

import numpy as np
from tqdm import tqdm

from beamontarget.engine import engine as std_engine
from beamontarget.engine import engine_gpu
from beamontarget.engine import engine_used
from beamontarget.engine.em_tables import field_tables, reaction_tables
from beamontarget.particles.particles import GaussianTwissBeam

TARGET_LAUNCH_S = 0.25           # aim for short launches (Windows display-driver timeout ~2 s)
MIN_CHUNK, MAX_CHUNK = 1 << 14, 1 << 23

# Recording (save_impact_data / pass-through diagnostic objects), see _build_kernel.
DEFAULT_GPU_RECORD_CAP = 1_000_000   # per object, when max_impact_records is None
RECORD_BUFFER_MIN, RECORD_BUFFER_MAX = 1 << 16, 1 << 20   # initial device buffer, records
CROSS_ADVANCE_M = 1.0e-5          # restart a step's mesh query this far past a crossed face
CROSS_DUPLICATE_M = 3.0e-5        # a crossing this close to the previous one is the same one
MAX_CROSSINGS_PER_STEP = 32
SAMPLE_KEY_DRAW = 1 << 30         # draw number of a particle's sampling key (far from physics draws)
MODE_RECORD, MODE_PASS = 1, 2     # bits of the per-object mode

_kernels = {}


def _build_kernel(record=False, path=False):
    """The EM kernel. record=False: the original kernel (no per-particle output).

    record=True adds, at code-generation time (wp.static), impact records for
    objects with MODE_RECORD and pass-through + crossing records for objects
    with MODE_PASS. A record is written to a fixed-size device buffer (atomic
    slot counter) only if the particle's sampling key (one uniform number per
    particle, from its own random stream at draw SAMPLE_KEY_DRAW, so the physics
    draws are unchanged) is <= the object's current threshold; the host keeps
    the max_impact_records smallest keys per object (bottom-k: a uniform random
    sample of the particles, the same particles on every object).

    path=True (implies record=True, same trajectories): traces only the
    particles listed in path_ids (global indices of a finished run, same seed)
    and writes every step end (and the final hit point) to the path buffers.
    """
    record = bool(record or path)
    path = bool(path)
    if (record, path) in _kernels:
        return _kernels[(record, path)]
    wp = engine_gpu._wp
    rng_key, rng_uniform, rng_normal = engine_gpu.define_rng(wp)
    REC = record
    PATH = path
    k_deco = wp.kernel(module="unique") if REC else wp.kernel

    @wp.func
    def put_point(tid: int, i: int, x: wp.float64, y: wp.float64, z: wp.float64, q: int, e_ev: wp.float64,
                  path_cap: int, path_pos: wp.array(dtype=wp.float64), path_q: wp.array(dtype=wp.int32),
                  path_e: wp.array(dtype=wp.float64)):
        if i < path_cap:
            j = tid * path_cap + i
            path_pos[j * 3 + 0] = x
            path_pos[j * 3 + 1] = y
            path_pos[j * 3 + 2] = z
            path_q[j] = q
            path_e[j] = e_ev

    @wp.func
    def put_record(obj: int, s: int, face: int, q: int, gidx: wp.int64, ukey: wp.float64,
                   hx: wp.float64, hy: wp.float64, hz: wp.float64,
                   vx: wp.float64, vy: wp.float64, vz: wp.float64, e_ev: wp.float64,
                   rec_tau: wp.array(dtype=wp.float64), rec_total: wp.array(dtype=wp.int64),
                   rec_cnt: wp.array(dtype=wp.int32), rec_cap: int,
                   rec_i: wp.array(dtype=wp.int64), rec_f: wp.array(dtype=wp.float64)):
        wp.atomic_add(rec_total, obj, wp.int64(1))
        if ukey <= rec_tau[obj]:
            slot = wp.atomic_add(rec_cnt, 0, 1)
            if slot < rec_cap:
                sp = wp.sqrt(vx * vx + vy * vy + vz * vz)
                inv = wp.float64(0.0)
                if sp > wp.float64(1e-12):
                    inv = wp.float64(1.0) / sp
                rec_i[slot * 4 + 0] = wp.int64(s)
                rec_i[slot * 4 + 1] = wp.int64(face)
                rec_i[slot * 4 + 2] = wp.int64(q)
                rec_i[slot * 4 + 3] = gidx
                rec_f[slot * 8 + 0] = ukey
                rec_f[slot * 8 + 1] = hx
                rec_f[slot * 8 + 2] = hy
                rec_f[slot * 8 + 3] = hz
                rec_f[slot * 8 + 4] = vx * inv
                rec_f[slot * 8 + 5] = vy * inv
                rec_f[slot * 8 + 6] = vz * inv
                rec_f[slot * 8 + 7] = e_ev

    @wp.func
    def field_value(c: int, x: wp.float64, y: wp.float64, modes: wp.array(dtype=wp.int32),
                    fvals: wp.array(dtype=wp.float64), fscales: wp.array(dtype=wp.float64),
                    lx: wp.array(dtype=wp.float64), ly: wp.array(dtype=wp.float64),
                    loff: wp.array(dtype=wp.int32), llen: wp.array(dtype=wp.int32),
                    rid: wp.array(dtype=wp.float64)):
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        mo = modes[c]
        val = zero
        if mo == 1:
            val = fvals[c] * fscales[c]
        elif mo == 2:
            fo = int(loff[c])
            flast = fo + int(llen[c]) - 1
            if x <= lx[fo]:
                val = ly[fo] * fscales[c]
            elif x >= lx[flast]:
                val = ly[flast] * fscales[c]
            else:
                flo = fo
                fhi = flast
                while fhi - flo > 1:
                    fmid = (flo + fhi) // 2
                    if lx[fmid] <= x:
                        flo = fmid
                    else:
                        fhi = fmid
                fw = (x - lx[flo]) / (lx[fhi] - lx[flo])
                val = (ly[flo] * (one - fw) + ly[fhi] * fw) * fscales[c]
        elif mo == 3:
            vr = rid[c * 3 + 0]
            if x > rid[c * 3 + 1] and x < rid[c * 3 + 2]:
                mag = vr / wp.float64(0.108)
                if y > wp.float64(0.118) and y < wp.float64(0.24):
                    val = -mag
                elif y > zero and y < wp.float64(0.118):
                    val = mag
                elif y > wp.float64(-0.118) and y < zero:
                    val = -mag
                elif y > wp.float64(-0.24) and y < wp.float64(-0.118):
                    val = mag
            val = val * fscales[c]
        return val

    @k_deco
    def em_trace(mesh: wp.uint64,
                 offsets: wp.array(dtype=wp.int64), n_sources: int,
                 center: wp.array(dtype=wp.vec3), uvec: wp.array(dtype=wp.vec3),
                 vvec: wp.array(dtype=wp.vec3), mdir: wp.array(dtype=wp.vec3),
                 pos_scale: wp.array(dtype=wp.vec2), ang_scale: wp.array(dtype=wp.vec2),
                 alpha: wp.array(dtype=wp.vec2), erange: wp.array(dtype=wp.vec2),
                 cur_pp: wp.array(dtype=wp.float64), src_mass: wp.array(dtype=wp.float64),
                 src_charge: wp.array(dtype=wp.int32),
                 start: wp.int64, count: int, seed: wp.uint64,
                 step_len: wp.float64, max_steps: int,
                 max_gyro: wp.float64, max_defl: wp.float64, log_keep: wp.float64,
                 modes: wp.array(dtype=wp.int32), fvals: wp.array(dtype=wp.float64),
                 fscales: wp.array(dtype=wp.float64), lx: wp.array(dtype=wp.float64),
                 ly: wp.array(dtype=wp.float64), loff: wp.array(dtype=wp.int32),
                 llen: wp.array(dtype=wp.int32), rid: wp.array(dtype=wp.float64),
                 rx_on: int, xs_mode: int, xs_e0: wp.float64, xs_de: wp.float64,
                 xs_tab: wp.array(dtype=wp.float64), xs_n: int, xs_const: wp.array(dtype=wp.float64),
                 dens_mode: int, dens_bg: wp.float64, dens_s: wp.array(dtype=wp.float64),
                 dens_v: wp.array(dtype=wp.float64), dens_dir: wp.vec3d,
                 use_bb: int, bbmin: wp.vec3d, bbmax: wp.vec3d, max_dist: wp.float64, min_e: wp.float64,
                 dkd: int, fine_on: int, fine_lo: wp.vec3d, fine_hi: wp.vec3d, fine_step: wp.float64,
                 frac_mode: int, frac_const: wp.float64, frac_table: wp.array(dtype=wp.float64),
                 frac_e0: wp.float64, frac_de: wp.float64,
                 n_faces: int, acc: wp.array(dtype=wp.float64), counters: wp.array(dtype=wp.int64),
                 face_obj: wp.array(dtype=wp.int32), obj_mode: wp.array(dtype=wp.int32),
                 rec_tau: wp.array(dtype=wp.float64), rec_total: wp.array(dtype=wp.int64),
                 rec_cnt: wp.array(dtype=wp.int32), rec_cap: int,
                 rec_i: wp.array(dtype=wp.int64), rec_f: wp.array(dtype=wp.float64),
                 path_ids: wp.array(dtype=wp.int64), path_cap: int, path_n: wp.array(dtype=wp.int32),
                 path_pos: wp.array(dtype=wp.float64), path_q: wp.array(dtype=wp.int32),
                 path_e: wp.array(dtype=wp.float64)):
        tid = wp.tid()
        if tid >= count:
            return
        QE = wp.float64(1.602176634e-19)
        gidx = start + wp.int64(tid)
        if wp.static(PATH):
            gidx = path_ids[tid]
        # --- which source (binary search over cumulative counts)
        lo_s = int(0)
        hi_s = n_sources - 1
        while lo_s < hi_s:
            mid_s = (lo_s + hi_s + 1) // 2
            if offsets[mid_s] <= gidx:
                lo_s = mid_s
            else:
                hi_s = mid_s - 1
        s = lo_s
        # Counter-based random numbers: one stream per global particle index.
        key = rng_key(seed, gidx)
        # --- sample the particle (same formulas as GaussianTwissBeam.generate)
        u1x = float(rng_normal(key, 0))
        u2x = float(rng_normal(key, 2))
        u1y = float(rng_normal(key, 4))
        u2y = float(rng_normal(key, 6))
        ps = pos_scale[s]
        an = ang_scale[s]
        al = alpha[s]
        xpos = ps[0] * u1x
        xpr = an[0] * (-al[0] * u1x + u2x)
        ypos = ps[1] * u1y
        ypr = an[1] * (-al[1] * u1y + u2y)
        o32 = center[s] + xpos * uvec[s] + ypos * vvec[s]
        d32 = wp.normalize(mdir[s] + xpr * uvec[s] + ypr * vvec[s])
        er = erange[s]
        # Uniform over the range in either order, as numpy's uniform(lo, hi) does.
        e0 = wp.float64(er[0]) + (wp.float64(er[1]) - wp.float64(er[0])) * rng_uniform(key, 8)
        draw = int(9)
        m = src_mass[s]
        q = src_charge[s]
        cur = cur_pp[s]
        sp0 = wp.sqrt(wp.max(wp.float64(2.0) * wp.max(e0, wp.float64(0.0)) * QE / wp.max(m, wp.float64(1e-30)), wp.float64(0.0)))
        px = wp.float64(o32[0]); py = wp.float64(o32[1]); pz = wp.float64(o32[2])
        vx = wp.float64(d32[0]) * sp0; vy = wp.float64(d32[1]) * sp0; vz = wp.float64(d32[2]) * sp0
        travel = wp.float64(0.0)
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        alive = int(1)
        k = int(0)
        ukey = wp.float64(1.0)
        has_lc = int(0)                    # last crossing of a pass-through face
        lcx = zero; lcy = zero; lcz = zero
        if wp.static(REC):
            ukey = rng_uniform(key, SAMPLE_KEY_DRAW)
        npt = int(0)
        if wp.static(PATH):
            put_point(tid, npt, px, py, pz, q, wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE,
                      path_cap, path_pos, path_q, path_e)
            npt += 1
        while alive == 1 and k < max_steps:
            k += 1
            speed = wp.sqrt(wp.max(vx * vx + vy * vy + vz * vz, zero))
            if speed <= wp.float64(1e-12):
                alive = 0
                break
            jitter = wp.float64(0.9) + wp.float64(0.2) * rng_uniform(key, draw)
            draw += 1
            dt = step_len * jitter / speed
            # --- fine-step region: shorten a step whose straight path would touch the box
            if fine_on == 1:
                t_in = zero
                t_out = dt
                for c in range(3):
                    pc = px
                    vc = vx
                    if c == 1:
                        pc = py
                        vc = vy
                    elif c == 2:
                        pc = pz
                        vc = vz
                    if wp.abs(vc) < wp.float64(1e-300):
                        if pc < fine_lo[c] or pc > fine_hi[c]:
                            t_in = one
                            t_out = zero
                    else:
                        ta = (fine_lo[c] - pc) / vc
                        tb = (fine_hi[c] - pc) / vc
                        if ta > tb:
                            tsw = ta
                            ta = tb
                            tb = tsw
                        t_in = wp.max(t_in, ta)
                        t_out = wp.min(t_out, tb)
                if t_in <= t_out:
                    dt = wp.min(dt, fine_step * jitter / speed)
            # --- fields at the start of the step (they set the step limits)
            bx = field_value(0, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            by = field_value(1, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            bz = field_value(2, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            ex = field_value(3, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            ey = field_value(4, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            ez = field_value(5, px, py, modes, fvals, fscales, lx, ly, loff, llen, rid)
            qm = wp.float64(q) * QE / wp.max(m, wp.float64(1e-30))
            bmag = wp.sqrt(bx * bx + by * by + bz * bz)
            # --- adaptive step limits (same jitter scaling as the CPU engines)
            if max_gyro > zero:
                omega = wp.abs(qm) * bmag
                if omega > zero:
                    dt = wp.min(dt, max_gyro * (jitter / wp.float64(1.1)) / omega)
            if max_defl > zero and q != 0:
                emag = wp.sqrt(ex * ex + ey * ey + ez * ez)
                turn = wp.abs(qm) * (bmag + emag / speed)
                if turn > zero:
                    dt = wp.min(dt, max_defl * (jitter / wp.float64(1.1)) / turn)
            # cross-sections and density are needed for the reaction limit (start
            # of step) and for the reaction itself (end of step): computed in a
            # two-pass loop, r == 0 at the start, r == 1 at the end.
            nx = px; ny = py; nz = pz
            q_seg = q
            v0x = vx; v0y = vy; v0z = vz
            for r in range(2):
                if r == 0 and not (rx_on == 1 and log_keep > zero):
                    continue
                if r == 1:
                    if dkd == 1:
                        # drift-kick-drift: kick with the fields at the half-drift point
                        hx = px + vx * wp.float64(0.5) * dt
                        hy = py + vy * wp.float64(0.5) * dt
                        bx = field_value(0, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        by = field_value(1, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        bz = field_value(2, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        ex = field_value(3, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        ey = field_value(4, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                        ez = field_value(5, hx, hy, modes, fvals, fscales, lx, ly, loff, llen, rid)
                    # --- Boris push (charge at the start of the step)
                    h = qm * wp.float64(0.5) * dt
                    vmx = vx + ex * h; vmy = vy + ey * h; vmz = vz + ez * h
                    tx = bx * h; ty = by * h; tz = bz * h
                    t2 = tx * tx + ty * ty + tz * tz
                    sx = wp.float64(2.0) * tx / (one + t2)
                    sy = wp.float64(2.0) * ty / (one + t2)
                    sz = wp.float64(2.0) * tz / (one + t2)
                    vpx = vmx + (vmy * tz - vmz * ty)
                    vpy = vmy + (vmz * tx - vmx * tz)
                    vpz = vmz + (vmx * ty - vmy * tx)
                    vx = vmx + (vpy * sz - vpz * sy) + ex * h
                    vy = vmy + (vpz * sx - vpx * sz) + ey * h
                    vz = vmz + (vpx * sy - vpy * sx) + ez * h
                    if dkd == 1:
                        nx = px + (v0x + vx) * wp.float64(0.5) * dt
                        ny = py + (v0y + vy) * wp.float64(0.5) * dt
                        nz = pz + (v0z + vz) * wp.float64(0.5) * dt
                    else:
                        nx = px + vx * dt; ny = py + vy * dt; nz = pz + vz * dt
                    if use_bb == 1:
                        if (nx < bbmin[0] or ny < bbmin[1] or nz < bbmin[2]
                                or nx > bbmax[0] or ny > bbmax[1] or nz > bbmax[2]):
                            alive = 0      # leaves the box: step recorded, no reaction
                    if rx_on == 0 or alive == 0 or q < -1 or q > 1:
                        continue
                # position and speed where the rates are evaluated
                rxp = px; ryp = py; rzp = pz
                if r == 1:
                    rxp = nx; ryp = ny; rzp = nz
                spd = wp.sqrt(wp.max(vx * vx + vy * vy + vz * vz, zero))
                e_ev = wp.float64(0.5) * m * spd * spd / QE
                s0 = zero; s1 = zero; s2 = zero; s3 = zero
                if xs_mode == 1:
                    s0 = xs_const[0]; s1 = xs_const[1]; s2 = xs_const[2]; s3 = xs_const[3]
                else:
                    xi = (wp.log10(wp.max(e_ev, wp.float64(1e-300))) - xs_e0) / xs_de
                    xi = wp.clamp(xi, zero, wp.float64(xs_n - 1))
                    j0 = wp.min(int(xi), xs_n - 2)
                    xw = xi - wp.float64(j0)
                    s0 = xs_tab[0 * xs_n + j0] * (one - xw) + xs_tab[0 * xs_n + j0 + 1] * xw
                    s1 = xs_tab[1 * xs_n + j0] * (one - xw) + xs_tab[1 * xs_n + j0 + 1] * xw
                    s2 = xs_tab[2 * xs_n + j0] * (one - xw) + xs_tab[2 * xs_n + j0 + 1] * xw
                    s3 = xs_tab[3 * xs_n + j0] * (one - xw) + xs_tab[3 * xs_n + j0 + 1] * xw
                nd = dens_bg
                if dens_mode == 1:
                    sc = rxp * dens_dir[0] + ryp * dens_dir[1] + rzp * dens_dir[2]
                    nds = dens_s.shape[0]
                    if sc <= dens_s[0]:
                        nd = dens_v[0]
                    elif sc >= dens_s[nds - 1]:
                        nd = dens_v[nds - 1]
                    else:
                        dlo = int(0)
                        dhi = nds - 1
                        while dhi - dlo > 1:
                            dmid = (dlo + dhi) // 2
                            if dens_s[dmid] <= sc:
                                dlo = dmid
                            else:
                                dhi = dmid
                        dw = (sc - dens_s[dlo]) / (dens_s[dhi] - dens_s[dlo])
                        nd = dens_v[dlo] * (one - dw) + dens_v[dhi] * dw
                rate0 = wp.max(s0, zero) * spd * nd
                rate1 = wp.max(s1, zero) * spd * nd
                rate = zero
                if q == -1:
                    rate = rate0 + rate1
                elif q == 0:
                    rate = wp.max(s2, zero) * spd * nd
                else:
                    rate = wp.max(s3, zero) * spd * nd
                if r == 0:
                    if rate > zero:
                        dt = wp.min(dt, log_keep * (jitter / wp.float64(1.1)) / rate)
                    continue
                if rate > zero:
                    u = rng_uniform(key, draw)
                    draw += 1
                    u = wp.min(u, wp.float64(1.0 - 1.0e-7))
                    t_ev = -wp.log(one - u) / rate
                    if t_ev < dt:
                        if dkd == 1 and t_ev < wp.float64(0.5) * dt:
                            vx = v0x; vy = v0y; vz = v0z          # reaction before the kick
                            nx = px + vx * t_ev; ny = py + vy * t_ev; nz = pz + vz * t_ev
                        elif dkd == 1:
                            th = wp.float64(0.5) * dt
                            nx = px + v0x * th + vx * (t_ev - th)
                            ny = py + v0y * th + vy * (t_ev - th)
                            nz = pz + v0z * th + vz * (t_ev - th)
                        else:
                            nx = px + vx * t_ev; ny = py + vy * t_ev; nz = pz + vz * t_ev
                        if q == -1:
                            u2 = rng_uniform(key, draw)
                            draw += 1
                            if u2 < rate0 / rate:
                                q = 0
                            else:
                                q = 1
                        elif q == 0:
                            q = 1
                        else:
                            q = 0
            # --- this step's straight segment against the mesh
            dx = nx - px; dy = ny - py; dz = nz - pz
            seg = wp.sqrt(dx * dx + dy * dy + dz * dz)
            if seg > wp.float64(1e-14):
                inv = one / seg
                if wp.static(not REC):
                    origin = wp.vec3(float(px), float(py), float(pz))
                    direc = wp.vec3(float(dx * inv), float(dy * inv), float(dz * inv))
                    hit = wp.mesh_query_ray(mesh, origin, direc, float(seg) * 1.000001 + 1.0e-9)
                    if hit.result:
                        e_hit = wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE
                        fr = frac_const
                        if frac_mode == 1:
                            nt = frac_table.shape[0]
                            xr = (e_hit - frac_e0) / frac_de
                            if xr < zero or xr > wp.float64(nt - 1):
                                wp.atomic_add(counters, 2, wp.int64(1))   # outside the table: clamped
                            xf = wp.clamp(xr, zero, wp.float64(nt - 1))
                            jf = wp.min(int(xf), nt - 2)
                            wf = xf - wp.float64(jf)
                            fr = frac_table[jf] * (one - wf) + frac_table[jf + 1] * wf
                        qa = wp.abs(q_seg)
                        if qa < 1:
                            qa = 1
                        pw = e_hit * cur / wp.float64(qa) * fr
                        sidx = wp.clamp(q_seg + 1, 0, 2)
                        wp.atomic_add(acc, sidx * n_faces + hit.face, pw)
                        wp.atomic_add(counters, 0, wp.int64(1))
                        alive = 0
                        break
                else:
                    # Same query as above, repeated past each pass-through face
                    # crossed (diagnostic object: recorded, no power, no stop).
                    ux = dx * inv; uy = dy * inv; uz = dz * inv
                    direc = wp.vec3(float(ux), float(uy), float(uz))
                    lim_f = float(seg) * 1.000001 + 1.0e-9   # as in the query above
                    lim = wp.float64(lim_f)
                    t0 = zero
                    absorbed = int(0)
                    n_cross = int(0)
                    searching = int(1)
                    while searching == 1:
                        searching = 0
                        origin = wp.vec3(float(px + ux * t0), float(py + uy * t0), float(pz + uz * t0))
                        hit = wp.mesh_query_ray(mesh, origin, direc, lim_f - float(t0))
                        if hit.result:
                            e_hit = wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE
                            th = t0 + wp.float64(hit.t)
                            hx = px + ux * th; hy = py + uy * th; hz = pz + uz * th
                            ob = face_obj[hit.face]
                            mo_o = obj_mode[ob]
                            if (mo_o & MODE_PASS) != 0:
                                ddx = hx - lcx; ddy = hy - lcy; ddz = hz - lcz
                                dup = int(0)
                                if has_lc == 1 and ddx * ddx + ddy * ddy + ddz * ddz < wp.float64(CROSS_DUPLICATE_M * CROSS_DUPLICATE_M):
                                    dup = 1
                                if dup == 0:
                                    put_record(ob, s, hit.face, q_seg, gidx, ukey, hx, hy, hz, vx, vy, vz, e_hit,
                                               rec_tau, rec_total, rec_cnt, rec_cap, rec_i, rec_f)
                                    has_lc = 1
                                    lcx = hx; lcy = hy; lcz = hz
                                n_cross += 1
                                t0 = th + wp.float64(CROSS_ADVANCE_M)
                                if t0 < lim and n_cross < MAX_CROSSINGS_PER_STEP:
                                    searching = 1
                            else:
                                fr = frac_const
                                if frac_mode == 1:
                                    nt = frac_table.shape[0]
                                    xr = (e_hit - frac_e0) / frac_de
                                    if xr < zero or xr > wp.float64(nt - 1):
                                        wp.atomic_add(counters, 2, wp.int64(1))   # outside the table: clamped
                                    xf = wp.clamp(xr, zero, wp.float64(nt - 1))
                                    jf = wp.min(int(xf), nt - 2)
                                    wf = xf - wp.float64(jf)
                                    fr = frac_table[jf] * (one - wf) + frac_table[jf + 1] * wf
                                qa = wp.abs(q_seg)
                                if qa < 1:
                                    qa = 1
                                pw = e_hit * cur / wp.float64(qa) * fr
                                sidx = wp.clamp(q_seg + 1, 0, 2)
                                wp.atomic_add(acc, sidx * n_faces + hit.face, pw)
                                wp.atomic_add(counters, 0, wp.int64(1))
                                if (mo_o & MODE_RECORD) != 0:
                                    put_record(ob, s, hit.face, q_seg, gidx, ukey, hx, hy, hz, vx, vy, vz, e_hit,
                                               rec_tau, rec_total, rec_cnt, rec_cap, rec_i, rec_f)
                                if wp.static(PATH):
                                    put_point(tid, npt, hx, hy, hz, q_seg, e_hit, path_cap, path_pos, path_q, path_e)
                                    npt += 1
                                alive = 0
                                absorbed = 1
                    if absorbed == 1:
                        break
            travel = travel + seg
            px = nx; py = ny; pz = nz
            if wp.static(PATH):
                put_point(tid, npt, px, py, pz, q, wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE,
                          path_cap, path_pos, path_q, path_e)
                npt += 1
            if alive == 0:
                break
            if travel >= max_dist:                      # +inf when EM_MAX_DISTANCE_M is unset
                alive = 0
                break
            if min_e >= zero:
                e_now = wp.float64(0.5) * m * (vx * vx + vy * vy + vz * vz) / QE
                if e_now <= min_e:
                    alive = 0
                    break
        if alive == 1:
            wp.atomic_add(counters, 1, wp.int64(1))     # still in flight when max steps ran out
        if wp.static(PATH):
            path_n[tid] = npt

    _kernels[(record, path)] = em_trace
    return em_trace


FRACTION_TABLE_SIZE = 65537


def em_fraction_model(deposition_model, sources):
    """Deposition fraction for the GPU kernel: a constant, or a float64 table.

    Unlike ray mode, a particle's energy at the hit can differ from its start
    energy (the RID's electric field accelerates or decelerates ions), so the
    table spans 0 .. 2 x the highest source energy, with 65537 points (about
    27 eV apart for a 0.9 MeV beam), and the kernel counts hits outside it.
    The CPU engines evaluate deposition_model(e) exactly.
    """
    e_hi = max(max(float(s.energy_range[0]), float(s.energy_range[1])) for s in sources)
    hi = max(2.0 * e_hi, 1.0)
    grid = np.linspace(0.0, hi, FRACTION_TABLE_SIZE)
    vals = np.broadcast_to(np.asarray(deposition_model(grid), dtype=np.float64), grid.shape)
    if np.all(vals == vals[0]):
        return 0, float(vals[0]), np.zeros(2), 0.0, 1.0
    return 1, 0.0, np.ascontiguousarray(vals, dtype=np.float64), 0.0, float(grid[1] - grid[0])


def run_simulation_em_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list,
                          deposition_model, particle_batch_size, num_cpu_cores,
                          em_step_length_m, em_max_steps, em_max_distance_m=None,
                          em_min_energy_ev=None, external_field_cfg=None,
                          reaction_model_cfg=None, bounding_box_min_corner_m=None,
                          bounding_box_max_corner_m=None, save_impact_flags=None,
                          max_impact_records=None, em_bvh_checkpoint_distance_m=None,
                          em_min_steps_per_gyro_orbit=None, trajectory_export_enabled=False,
                          trajectory_export_max_particles=200, trajectory_export_dir=None,
                          em_max_deflection_per_step_deg=None, em_max_reaction_prob_per_step=None,
                          em_pusher="kd", em_fine_region_min_m=None, em_fine_region_max_m=None,
                          em_fine_step_length_m=None, diagnostic_flags=None, path_flags=None,
                          max_path_records=None):
    """GPU EM engine; returns (power per object, impact data, power per species).

    save_impact_flags / max_impact_records: per object, as in the standard
    engine: impact records of the particles that end on the object (a uniform
    random sample of at most max_impact_records, DEFAULT_GPU_RECORD_CAP when None).
    diagnostic_flags (GPU engine only; None or all False = unchanged behaviour):
    per object, True makes it pass-through: particles cross it without stopping
    or depositing power, and each crossing is recorded (same cap) in
    impact_data[i]["crossings"] = {"total", "stored", "records"}.
    path_flags / max_path_records (GPU engine only): per object, True replays
    after the run up to max_path_records (DEFAULT_PATH_RECORDS when None) of
    the particles that ended on the object and returns their full paths in
    impact_data[i]["paths"] (see replay_paths).
    """
    args = dict(particle_batch_size=particle_batch_size, num_cpu_cores=num_cpu_cores,
                em_step_length_m=em_step_length_m, em_max_steps=em_max_steps,
                em_max_distance_m=em_max_distance_m, em_min_energy_ev=em_min_energy_ev,
                external_field_cfg=external_field_cfg, reaction_model_cfg=reaction_model_cfg,
                bounding_box_min_corner_m=bounding_box_min_corner_m,
                bounding_box_max_corner_m=bounding_box_max_corner_m,
                save_impact_flags=save_impact_flags, max_impact_records=max_impact_records,
                em_bvh_checkpoint_distance_m=em_bvh_checkpoint_distance_m,
                em_min_steps_per_gyro_orbit=em_min_steps_per_gyro_orbit,
                trajectory_export_enabled=trajectory_export_enabled,
                trajectory_export_max_particles=trajectory_export_max_particles,
                trajectory_export_dir=trajectory_export_dir,
                em_max_deflection_per_step_deg=em_max_deflection_per_step_deg,
                em_max_reaction_prob_per_step=em_max_reaction_prob_per_step,
                em_pusher=em_pusher, em_fine_region_min_m=em_fine_region_min_m,
                em_fine_region_max_m=em_fine_region_max_m, em_fine_step_length_m=em_fine_step_length_m)

    def fallback(why):
        # The standard EM engine, unchanged, runs instead (never the fast engine:
        # a fallback must land on the reference implementation).
        print(f"  - WARNING: GPU EM engine not used: {why}. Running the standard EM engine instead.")
        if path_flags is not None and any(path_flags):
            print("  - WARNING: full paths of hits (save_paths_of_hits) need the GPU EM engine; "
                  "no paths are written.")
        if diagnostic_flags is not None and any(diagnostic_flags):
            print("  - WARNING: pass-through diagnostic objects need the GPU EM engine; in the standard "
                  "engine they absorb particles like any other object and no crossings are recorded.")
        return std_engine.run_simulation_em_track_then_bvh(
            scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model, **args)

    num_objects = len(face_counts)
    ok, desc = engine_gpu.gpu_status()
    if not ok:
        return fallback(desc)
    if num_objects == 0 or not particle_sources_list:
        return fallback("no geometry or no particles")
    if not all(type(s) is GaussianTwissBeam for s in particle_sources_list):
        return fallback("sources other than GaussianTwissBeam")
    try:
        F = field_tables(external_field_cfg)
        R = reaction_tables(reaction_model_cfg, particle_sources_list)
    except NotImplementedError as exc:
        return fallback(f"no table form ({exc})")

    try:
        return _run_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list,
                        deposition_model, desc, F, R, args, diagnostic_flags,
                        path_flags, max_path_records)
    except Exception as exc:   # compile error, out of GPU memory, driver reset (TDR), ...
        return fallback(f"the GPU run failed ({exc.__class__.__name__}: {exc})")


def _flag(flags, i):
    return flags is not None and i < len(flags) and bool(flags[i])


def record_modes(num_objects, save_impact_flags=None, diagnostic_flags=None, path_flags=None):
    """Per-object mode bits for the kernel: MODE_RECORD (impact records, also
    needed to pick the particles whose paths are replayed), MODE_PASS (pass-through)."""
    modes = np.zeros(num_objects, dtype=np.int32)
    for i in range(num_objects):
        if _flag(diagnostic_flags, i):
            modes[i] = MODE_PASS
        elif _flag(save_impact_flags, i) or _flag(path_flags, i):
            modes[i] = MODE_RECORD
    return modes


def record_caps(modes, save_impact_flags, max_impact_records, path_flags, max_path_records):
    """Records kept per object: enough for the impact file and for the paths."""
    n = len(modes)
    caps = []
    for i in range(n):
        if not modes[i]:
            caps.append(0)
            continue
        c_imp = None
        if modes[i] & MODE_PASS or _flag(save_impact_flags, i):
            c = max_impact_records[i] if max_impact_records is not None and i < len(max_impact_records) else None
            c_imp = DEFAULT_GPU_RECORD_CAP if c is None else int(c)
        c_path = None
        if _flag(path_flags, i) and not modes[i] & MODE_PASS:
            c = max_path_records[i] if max_path_records is not None and i < len(max_path_records) else None
            c_path = DEFAULT_PATH_RECORDS if c is None else int(c)
        caps.append(max(x for x in (c_imp, c_path) if x is not None))
    return caps


class RecordSampler:
    """Host side of the GPU records: a bottom-k sample per object.

    Every particle has one sampling key, uniform in (0, 1). For each object the
    sampler keeps the records with the `cap` smallest keys seen so far, which
    is a uniform random sample (without replacement) of the particles that
    produced records there, and the same particles on every object, so a
    particle's crossings and its impact can be matched by particle_id. After
    each launch, `tau` (the largest key kept, once an object is full) goes back
    to the GPU, which then writes only records with key <= tau.
    """

    def __init__(self, modes, caps):
        self.modes = np.asarray(modes, dtype=np.int32)
        n = len(self.modes)
        self.caps = [None if c is None else max(int(c), 0) for c in caps]
        self.tau = np.array([1.0 if (c is None or c > 0) else -1.0 for c in self.caps], dtype=np.float64)
        self.ints = [np.empty((0, 4), dtype=np.int64) for _ in range(n)]
        self.flts = [np.empty((0, 8), dtype=np.float64) for _ in range(n)]

    def add(self, rec_i, rec_f, face_obj):
        """Merge one launch's records (rec_i: (n, 4) source position, face, charge,
        particle id; rec_f: (n, 8) key, x, y, z, ux, uy, uz, energy). Returns True
        if tau changed."""
        if len(rec_i) == 0:
            return False
        objs = face_obj[rec_i[:, 1]]
        changed = False
        for o in np.unique(objs):
            sel = objs == o
            ii = np.concatenate([self.ints[o], rec_i[sel]])
            ff = np.concatenate([self.flts[o], rec_f[sel]])
            cap = self.caps[o]
            if cap is not None and len(ii) >= cap:
                if len(ii) > cap:
                    keep = np.argpartition(ff[:, 0], cap - 1)[:cap] if cap > 0 else np.empty(0, dtype=np.int64)
                    ii, ff = ii[keep], ff[keep]
                new_tau = float(ff[:, 0].max()) if cap > 0 else -1.0
                if new_tau != self.tau[o]:
                    self.tau[o] = new_tau
                    changed = True
            self.ints[o], self.flts[o] = ii, ff
        return changed

    def records(self, o, sources, cur_pp):
        """Rows as the standard engine's impact records, plus particle_id, sorted by particle_id."""
        ii, ff = self.ints[o], self.flts[o]
        order = np.lexsort((ff[:, 0], ii[:, 3]))
        rows = []
        for j in order:
            s = int(ii[j, 0])
            rows.append((int(sources[s].source_index), float(sources[s].mass), int(ii[j, 2]),
                         float(ff[j, 1]), float(ff[j, 2]), float(ff[j, 3]),
                         float(ff[j, 4]), float(ff[j, 5]), float(ff[j, 6]),
                         float(ff[j, 7]), float(cur_pp[s]), int(ii[j, 3])))
        return rows

    def impact_data(self, totals, sources, cur_pp):
        """impact_data list in the standard engine's layout; pass-through objects
        get their crossings under the "crossings" key (and no impacts)."""
        out = std_engine._empty_impact_data(len(self.modes))
        for o, mo in enumerate(self.modes):
            if mo & MODE_PASS:
                recs = self.records(o, sources, cur_pp)
                out[o]["crossings"] = {"total": int(totals[o]), "stored": len(recs), "records": recs}
            elif mo & MODE_RECORD:
                recs = self.records(o, sources, cur_pp)
                out[o].update(total_hits=int(totals[o]), stored_hits=len(recs), records=recs)
        return out


def _run_gpu(scene_mesh, face_offsets, face_counts, particle_sources_list, deposition_model,
             desc, F, R, args, diagnostic_flags=None, path_flags=None, max_path_records=None):
    em_step_length_m = args["em_step_length_m"]
    em_max_steps = args["em_max_steps"]
    em_max_distance_m = args["em_max_distance_m"]
    em_min_energy_ev = args["em_min_energy_ev"]
    em_min_steps_per_gyro_orbit = args["em_min_steps_per_gyro_orbit"]
    em_max_deflection_per_step_deg = args["em_max_deflection_per_step_deg"]
    em_max_reaction_prob_per_step = args["em_max_reaction_prob_per_step"]
    bounding_box_min_corner_m = args["bounding_box_min_corner_m"]
    bounding_box_max_corner_m = args["bounding_box_max_corner_m"]
    num_objects = len(face_counts)
    wp = engine_gpu._wp
    modes = record_modes(num_objects, args["save_impact_flags"], diagnostic_flags, path_flags)
    rec_on = bool(modes.any())
    kern = _build_kernel(rec_on)
    print("\nInitializing GPU EM engine...")
    print(f"  - Device: {desc}")
    t0 = time.perf_counter()
    scene = engine_gpu.GpuScene(scene_mesh)
    dev = scene.device
    prm = engine_gpu._twiss_parameters(particle_sources_list)
    frac_mode, frac_const, frac_table, frac_e0, frac_de = em_fraction_model(
        deposition_model, particle_sources_list)
    max_gyro = (2.0 * np.pi / float(em_min_steps_per_gyro_orbit)) if em_min_steps_per_gyro_orbit else -1.0
    max_defl = np.deg2rad(float(em_max_deflection_per_step_deg)) if em_max_deflection_per_step_deg else -1.0
    p_max = float(em_max_reaction_prob_per_step) if em_max_reaction_prob_per_step else -1.0
    log_keep = -math.log1p(-p_max) if 0.0 < p_max < 1.0 else -1.0
    from beamontarget.engine.em_tables import pusher_options
    dkd, fine = pusher_options(args["em_pusher"], args["em_fine_region_min_m"],
                               args["em_fine_region_max_m"], args["em_fine_step_length_m"])
    use_bb = bounding_box_min_corner_m is not None and bounding_box_max_corner_m is not None
    bbmin = np.minimum(bounding_box_min_corner_m, bounding_box_max_corner_m) if use_bb else np.zeros(3)
    bbmax = np.maximum(bounding_box_min_corner_m, bounding_box_max_corner_m) if use_bb else np.zeros(3)

    def a(x, dtype):
        np_t = {wp.float64: np.float64, wp.int32: np.int32, wp.int64: np.int64, wp.float32: np.float32}
        if dtype in np_t:
            return wp.array(np.ascontiguousarray(x, dtype=np_t[dtype]).reshape(-1), dtype=dtype, device=dev)
        return wp.array(np.ascontiguousarray(x, dtype=np.float32), dtype=dtype, device=dev)

    cur_pp = [s.total_current / s.num_particles if s.num_particles > 0 else 0.0 for s in particle_sources_list]
    src_mass = [float(s.mass) for s in particle_sources_list]
    src_charge = [int(s.charge_state) for s in particle_sources_list]
    nf = scene.num_faces
    acc = wp.zeros(3 * nf, dtype=wp.float64, device=dev)
    counters = wp.zeros(3, dtype=wp.int64, device=dev)   # hits, out of steps, outside fraction table
    static = [
        wp.array(prm["offsets"], dtype=wp.int64, device=dev), len(particle_sources_list),
        a(prm["center"], wp.vec3), a(prm["uvec"], wp.vec3), a(prm["vvec"], wp.vec3), a(prm["mdir"], wp.vec3),
        a(prm["pos_scale"], wp.vec2), a(prm["ang_scale"], wp.vec2), a(prm["alpha"], wp.vec2),
        a(prm["erange"], wp.vec2), a(cur_pp, wp.float64), a(src_mass, wp.float64), a(src_charge, wp.int32)]
    physics = [
        float(em_step_length_m), int(em_max_steps), float(max_gyro), float(max_defl), float(log_keep),
        a(F.modes, wp.int32), a(F.values, wp.float64), a(F.scales, wp.float64), a(F.line_x, wp.float64),
        a(F.line_y, wp.float64), a(F.line_off, wp.int32), a(F.line_len, wp.int32), a(F.rid, wp.float64),
        int(R.enabled), int(R.xs_mode), float(R.xs_log10_e0), float(R.xs_dlog10),
        a(R.xs_table, wp.float64), int(R.xs_table.shape[1]), a(R.xs_const, wp.float64),
        int(R.dens_mode), float(R.dens_background), a(R.dens_s, wp.float64), a(R.dens_v, wp.float64),
        wp.vec3d(*[float(x) for x in R.dens_dir]),
        int(use_bb), wp.vec3d(*[float(x) for x in bbmin]), wp.vec3d(*[float(x) for x in bbmax]),
        float(em_max_distance_m) if em_max_distance_m is not None else float("inf"),
        float(em_min_energy_ev) if em_min_energy_ev is not None else -1.0,
        int(dkd), int(fine[0] > 0 and fine[7] < float(em_step_length_m)),
        wp.vec3d(*[float(x) for x in fine[1:4]]), wp.vec3d(*[float(x) for x in fine[4:7]]), float(fine[7]),
        int(frac_mode), wp.float64(frac_const), a(frac_table, wp.float64),
        wp.float64(frac_e0), wp.float64(frac_de), int(nf)]

    # Records (save_impact_data / pass-through objects): bounded device buffer.
    if rec_on:
        if nf != int(np.sum(face_counts)):
            raise RuntimeError("mesh face count does not match the objects' face counts")
        caps = record_caps(modes, args["save_impact_flags"], args["max_impact_records"],
                           path_flags, max_path_records)
        sampler = RecordSampler(modes, caps)
        face_obj_np = np.repeat(np.arange(num_objects, dtype=np.int32), np.asarray(face_counts, dtype=np.int64))
        face_obj = a(face_obj_np, wp.int32)
        obj_mode = a(modes, wp.int32)
        rec_tau = a(sampler.tau, wp.float64)
        rec_total = wp.zeros(num_objects, dtype=wp.int64, device=dev)
        buf_cap = int(min(RECORD_BUFFER_MAX, max(RECORD_BUFFER_MIN, 2 * sum(c for c in caps if c))))
        for i in range(num_objects):
            if modes[i]:
                kind = "pass-through, crossings recorded" if modes[i] & MODE_PASS else "impacts recorded"
                print(f"  - Object {i}: {kind} (at most {caps[i]:,} records)")
    else:
        sampler = None
        face_obj = obj_mode = wp.zeros(1, dtype=wp.int32, device=dev)
        rec_tau = wp.zeros(1, dtype=wp.float64, device=dev)
        rec_total = wp.zeros(1, dtype=wp.int64, device=dev)
        buf_cap = 0
    rec_cnt = wp.zeros(1, dtype=wp.int32, device=dev)
    no_paths = [wp.zeros(1, dtype=wp.int64, device=dev), 0, wp.zeros(1, dtype=wp.int32, device=dev),
                wp.zeros(3, dtype=wp.float64, device=dev), wp.zeros(1, dtype=wp.int32, device=dev),
                wp.zeros(1, dtype=wp.float64, device=dev)]
    rec_i = wp.zeros(max(4 * buf_cap, 4), dtype=wp.int64, device=dev)
    rec_f = wp.zeros(max(8 * buf_cap, 8), dtype=wp.float64, device=dev)

    def tail(acc_, counters_, total_):
        return [acc_, counters_, face_obj, obj_mode, rec_tau, total_, rec_cnt, int(buf_cap), rec_i, rec_f,
                *no_paths]
    wp.synchronize()
    print(f"  - Mesh BVH and tables on the GPU in {time.perf_counter() - t0:.1f} s; "
          f"reactions {'on' if R.enabled else 'off'}"
          + (f"; deflection <= {em_max_deflection_per_step_deg} deg/step" if max_defl > 0 else "")
          + (f"; reaction probability <= {p_max:g}/step" if log_keep > 0 else ""))
    print(f"  - Pusher: {'drift-kick-drift' if dkd else 'kick-drift'}"
          + (f"; fine-step region {fine[1:4].tolist()} .. {fine[4:7].tolist()} m, step {fine[7]:g} m"
             if fine[0] > 0 else ""))

    total = int(prm["offsets"][-1])
    t1 = time.perf_counter()
    seed = engine_gpu.run_seed()                 # one 64-bit seed per run (np.random.seed works)
    start, chunk = 0, MIN_CHUNK
    with tqdm(total=total, desc="GPU EM particles", unit="p", unit_scale=True) as pbar:
        while start < total:
            count = min(chunk, total - start)
            head = [scene.mesh.id, *static, wp.int64(start), count, wp.uint64(seed), *physics]
            if rec_on:
                rec_cnt.zero_()
            tl = time.perf_counter()
            wp.launch(kern, dim=count, device=dev, inputs=head + tail(acc, counters, rec_total))
            wp.synchronize_device(dev)
            dt_l = time.perf_counter() - tl
            if rec_on:
                n_rec = int(rec_cnt.numpy()[0])
                if n_rec > buf_cap:
                    # Buffer too small for this launch: grow it and trace the same
                    # particles again (same random streams, so the same records),
                    # into throw-away power sums and counters.
                    buf_cap = 1 << int(math.ceil(math.log2(n_rec)))
                    rec_i = wp.zeros(4 * buf_cap, dtype=wp.int64, device=dev)
                    rec_f = wp.zeros(8 * buf_cap, dtype=wp.float64, device=dev)
                    rec_cnt.zero_()
                    wp.launch(kern, dim=count, device=dev,
                              inputs=head + tail(wp.zeros_like(acc), wp.zeros_like(counters),
                                                 wp.zeros_like(rec_total)))
                    wp.synchronize_device(dev)
                    n_rec = int(rec_cnt.numpy()[0])
                if n_rec:
                    ri = rec_i[:4 * n_rec].numpy().reshape(n_rec, 4)
                    rf = rec_f[:8 * n_rec].numpy().reshape(n_rec, 8)
                    if sampler.add(ri, rf, face_obj_np):
                        wp.copy(rec_tau, wp.array(sampler.tau, dtype=wp.float64, device=dev))
            start += count
            pbar.update(count)
            # Size the next launch for ~TARGET_LAUNCH_S: grow by at most 2x, shrink at once.
            # Launch time per particle varies along the source list (slow sources,
            # e.g. ones aimed into the RID), so growth stays cautious.
            scale = TARGET_LAUNCH_S / max(dt_l, 1e-3)
            chunk = int(min(MAX_CHUNK, max(MIN_CHUNK, count * min(scale, 2.0))))
    elapsed = time.perf_counter() - t1
    hits, lost, off_table = (int(x) for x in counters.numpy())
    print(f"  - Traced {total:,} particles in {elapsed:.1f} s ({total / max(elapsed, 1e-9) / 1e6:.2f} M particles/s); "
          f"{hits:,} hit the geometry")
    if lost:
        print(f"  WARNING: {lost:,} of {total:,} particles were still in flight when EM_MAX_STEPS "
              f"({int(em_max_steps)}) ran out and deposited nothing.")

    if off_table:
        print(f"  WARNING: {off_table:,} hits had an energy outside the deposition-fraction table "
              f"({frac_e0:.4g} .. {frac_e0 + frac_de * (len(frac_table) - 1):.4g} eV) and used its edge value.")

    acc_np = acc.numpy().reshape(3, nf)

    def split(x):
        return [x[int(o):int(o) + int(c)].astype(np.float32) for o, c in zip(face_offsets, face_counts)]

    per_species = {q: split(acc_np[q + 1]) for q in (-1, 0, 1) if acc_np[q + 1].any()}
    total_acc = acc_np.sum(axis=0)
    final_power = split(total_acc)
    total_dep = float(total_acc.sum())
    print(f"Total power deposited: {total_dep:.2f} W")
    for q in sorted(per_species):
        sp = float(acc_np[q + 1].sum())
        print(f"  Species {({-1: 'H-', 0: 'H0', 1: 'H+'})[q]}: {sp:.2f} W ({100 * sp / total_dep if total_dep else 0:.1f}%)")

    impact_data = std_engine._empty_impact_data(num_objects)
    if rec_on:
        impact_data = sampler.impact_data(rec_total.numpy(), particle_sources_list, cur_pp)
        for i, d in enumerate(impact_data):
            if "crossings" in d:
                c = d["crossings"]
                print(f"  Object {i}: {c['total']:,} crossings (pass-through), {c['stored']:,} recorded")
            elif modes[i]:
                print(f"  Object {i}: {d['total_hits']:,} impacts, {d['stored_hits']:,} recorded")
        if path_flags is not None and any(path_flags):
            def launch_paths(ids, cap, n_out, pos_out, q_out, e_out):
                scratch = wp.zeros(1, dtype=wp.int32, device=dev)
                wp.launch(path_kern, dim=len(ids), device=dev,
                          inputs=[scene.mesh.id, *static, wp.int64(0), len(ids), wp.uint64(seed), *physics,
                                  wp.zeros_like(acc), wp.zeros_like(counters), face_obj, obj_mode, rec_tau,
                                  wp.zeros_like(rec_total), scratch, 0, rec_i, rec_f,
                                  wp.array(np.asarray(ids, dtype=np.int64), dtype=wp.int64, device=dev),
                                  int(cap), n_out, pos_out, q_out, e_out])
                wp.synchronize_device(dev)
            path_kern = _build_kernel(record=True, path=True)
            for i in range(num_objects):
                if not _flag(path_flags, i) or modes[i] & MODE_PASS:
                    continue
                c = max_path_records[i] if max_path_records is not None and i < len(max_path_records) else None
                n_want = DEFAULT_PATH_RECORDS if c is None else int(c)
                ii, ff = sampler.ints[i], sampler.flts[i]
                pick = np.argsort(ff[:, 0], kind="stable")[:n_want]     # smallest keys: still uniform
                tp = time.perf_counter()
                impact_data[i]["paths"] = replay_paths(
                    launch_paths, wp, dev, ii[pick, 3], int(em_max_steps) + 2,
                    expected_end=ff[pick, 1:4], sources=particle_sources_list, src_pos=ii[pick, 0])
                pth = impact_data[i]["paths"]
                print(f"  Object {i}: full paths of {len(pth['particle_id']):,} of its {d_total(impact_data[i]):,} "
                      f"hits replayed in {time.perf_counter() - tp:.1f} s; end point vs impact: "
                      f"max {pth['max_end_deviation_m']:.2e} m")

    if args["trajectory_export_enabled"]:
        _export_trajectories(scene_mesh, face_offsets, face_counts, particle_sources_list,
                             deposition_model, args)
    engine_used.record("em-gpu")
    return final_power, impact_data, per_species


DEFAULT_PATH_RECORDS = 1000      # per object, when max_path_records is None
PATH_BUFFER_BYTES = 256 << 20     # device memory for one group of replayed paths


def d_total(d):
    return int(d.get("total_hits", 0))


def replay_paths(launch, wp, dev, particle_ids, cap, expected_end=None, sources=None, src_pos=None):
    """Trace again the particles `particle_ids` of a finished run and return their paths.

    The random streams depend only on (run seed, particle id), so each particle
    follows exactly the same path as in the run. `launch(ids, cap, n, pos, q, e)`
    runs the path kernel. Returns a dict of lists (one entry per particle):
    particle_id, source_index, points (n, 3), charge_state (n,), kinetic_energy_eV (n,),
    plus max_end_deviation_m: largest distance between a path's last point and
    the impact point recorded in the run (0 when it is reproduced exactly).
    """
    ids = np.asarray(particle_ids, dtype=np.int64)
    out = {"particle_id": [], "source_index": [], "points": [], "charge_state": [],
           "kinetic_energy_eV": [], "max_end_deviation_m": 0.0}
    group = max(1, int(PATH_BUFFER_BYTES // (cap * 36)))
    for g0 in range(0, len(ids), group):
        gi = ids[g0:g0 + group]
        n = len(gi)
        n_out = wp.zeros(n, dtype=wp.int32, device=dev)
        pos_out = wp.zeros(n * cap * 3, dtype=wp.float64, device=dev)
        q_out = wp.zeros(n * cap, dtype=wp.int32, device=dev)
        e_out = wp.zeros(n * cap, dtype=wp.float64, device=dev)
        launch(gi, cap, n_out, pos_out, q_out, e_out)
        nn = n_out.numpy()
        pos = pos_out.numpy().reshape(n, cap, 3)
        qq = q_out.numpy().reshape(n, cap)
        ee = e_out.numpy().reshape(n, cap)
        for j in range(n):
            k = min(int(nn[j]), cap)
            out["particle_id"].append(int(gi[j]))
            out["source_index"].append(int(sources[int(src_pos[g0 + j])].source_index) if sources is not None else -1)
            out["points"].append(pos[j, :k].copy())
            out["charge_state"].append(qq[j, :k].copy())
            out["kinetic_energy_eV"].append(ee[j, :k].copy())
            if expected_end is not None and k:
                dev_m = float(np.linalg.norm(pos[j, k - 1] - expected_end[g0 + j]))
                out["max_end_deviation_m"] = max(out["max_end_deviation_m"], dev_m)
    return out


def _export_trajectories(scene_mesh, face_offsets, face_counts, sources, deposition_model, args):
    """~TRAJECTORY_EXPORT_MAX_PARTICLES tracks from a small separate sample.

    The kernel keeps no per-particle data, so the particles the standard engine
    would record (the first ones of each beam origin, in source order;
    engine_gpu.trajectory_sample_plan) are traced again by the standard EM
    engine itself, which writes trajectories.vtp. Their power is not added.
    """
    try:
        t0 = time.perf_counter()
        small = []
        for pos, n in engine_gpu.trajectory_sample_plan(sources, args["trajectory_export_max_particles"]):
            c = copy.copy(sources[pos])
            c.num_particles = n
            small.append(c)
        if not small:
            return
        kw = dict(args)
        kw["num_cpu_cores"] = 1
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            std_engine.run_simulation_em_track_then_bvh(scene_mesh, face_offsets, face_counts, small,
                                                        deposition_model, **kw)
        print(f"  - Trajectory export: tracks of {sum(c.num_particles for c in small):,} particles selected "
              f"as in the standard engine, traced by it ({time.perf_counter() - t0:.1f} s; "
              "not added to the deposited power)")
    except Exception as exc:  # never lose a finished run over the trajectory sample
        print(f"  - WARNING: trajectory export failed: {exc}")
