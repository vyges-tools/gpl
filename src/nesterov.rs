// SPDX-License-Identifier: Apache-2.0
//! Nesterov global placement (the ePlace electrostatic model): the placer's cells (`GCell`), nets
//! (`GNet`) and pins (`GPin`) over the bin grid, filler cells, the density field from a 2-D DCT
//! Poisson solve, the weighted-average (WA) wirelength gradient, and the accelerated descent with
//! back-tracking — in the reference's call sequence, each stage its own function.
//!
//! Scope: the plain mode over the top level and every region group (`NesterovBaseCommon` shared,
//! one `NesterovBase` per region, `NesterovPlace` looping over them) — no clusters, no IO-pin
//! cells, no timing-driven or routability modes, no virtual CTS. Anything else is refused by the
//! caller.
//!
//! ⛔ **Every value is the reference's type, and every expression its evaluation order.** The
//! cells' coordinates, gradients, step length and penalty are `float`; several expressions mix in
//! a `double` literal (`1.0 - coef · x`, `stepLength · 0.95`, the phi coefficient's `pow`) and
//! are computed in `f64` here exactly where they are there; the wavenumbers and the √2 density
//! threshold are `long double` ([`crate::ld`]). Sums run in the reference's order (bins in index
//! order, cells in placement order, a net's pins in the net's order). The iteration count is a
//! value: one ulp early moves the convergence iteration and every row after it.

// Index loops over the parallel per-cell arrays read as the reference's loops read.
#![allow(clippy::needless_range_loop)]

use crate::ld::{self, Ld};
use crate::log::{refuse, Log, Res};
use crate::normal::{normal, uniform_int, Mt19937};
use crate::ooura;
use crate::placer_base::{Base, Common, Design};
use crate::initial_place::Ip;
use crate::io_pins::{self, Die, Seg};
use std::collections::HashMap;
use crate::route_base::{RouteBase, RouteVars, Router};

/// `PlaceOptions` as the plain Nesterov mode reads them.
#[derive(Debug, Clone)]
pub struct Opts {
    pub density: f32,
    pub uniform_density: bool,
    pub bin_cnt: Option<i32>,
    pub init_density_penalty: f32,
    pub init_wirelength_coef: f32,
    pub min_phi_coef: f32,
    pub max_phi_coef: f32,
    pub overflow: f32,
    pub reference_hpwl: f32,
    pub max_iter: i32,
    pub seed: i32,
    pub perturb_dist: f32,
    pub disable_revert_if_diverge: bool,
    pub pad_left: i32,
    /// `routability_driven_mode`, with `RouteBaseVars`.
    pub routability: Option<RouteVars>,
    /// `routability_end_overflow` (`-routability_check_overflow`).
    pub routability_end_overflow: f32,
    pub routability_snapshot_overflow: f32,
    /// `placeIosMode` (`-place_ios`): the movable ports placed with the cells.
    pub place_ios: bool,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            density: 0.7,
            uniform_density: false,
            bin_cnt: None,
            init_density_penalty: 0.00008,
            init_wirelength_coef: 0.25,
            min_phi_coef: 0.95,
            max_phi_coef: 1.05,
            overflow: 0.1,
            reference_hpwl: 0.0,
            max_iter: 5000,
            seed: 1,
            perturb_dist: -1.0,
            disable_revert_if_diverge: false,
            pad_left: 0,
            routability: None,
            routability_end_overflow: 0.3,
            routability_snapshot_overflow: 0.6,
            place_ios: false,
        }
    }
}

const MIN_WIRELENGTH_FORCE_BAR: f32 = -300.0;
const MAX_BACK_TRACK: i32 = 10;
const MIN_PRECONDITIONER: f32 = 1.0;
const MAX_RECURSION_WL_COEF: i32 = 10;
const MAX_RECURSION_INIT_SLP_COEF: i32 = 10;
const REFERENCE_HPWL_FLOOR: f32 = 446_000_000.0;
/// The fraction of the design's HPWL a derived reference HPWL spans. Upstream `6ce7bdb41ad`
/// (2026-10-05) cut it from 1.0 to 0.01, because 1.0 let large designs take steps that were too large.
const REFERENCE_HPWL_FRACTION: f32 = 0.01;

/// `NesterovPlaceVars::referenceHpwl`: the user's `-reference_hpwl` when it is set, otherwise the
/// larger of the floor and the fraction of the design's HPWL. The arithmetic is in f32, as upstream's is.
fn derived_reference_hpwl(user: f32, design_hpwl: i64) -> f32 {
    if user > 0.0 { user } else { REFERENCE_HPWL_FLOOR.max(REFERENCE_HPWL_FRACTION * design_hpwl as f32) }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FloatPoint {
    pub x: f32,
    pub y: f32,
}

impl FloatPoint {
    fn new(x: f32, y: f32) -> FloatPoint {
        FloatPoint { x, y }
    }
}

/// `GCell`: a placed instance (`inst`, its index in [`Common::insts`]) or a filler.
#[derive(Debug, Clone, Default)]
pub struct GCell {
    pub inst: Option<usize>,
    pub macro_: bool,
    pub lx: i32,
    pub ly: i32,
    pub ux: i32,
    pub uy: i32,
    pub dlx: i32,
    pub dly: i32,
    pub dux: i32,
    pub duy: i32,
    pub density_scale: f32,
    pub pins: Vec<usize>,
    pub locked: bool,
    /// A placement cluster's instances, in its order (`inst` is the first); empty for a cell of
    /// one instance or a filler.
    pub members: Vec<usize>,
}

impl GCell {
    /// `GCell(cx, cy, dx, dy)`: a filler, halves truncated.
    fn filler(cx: i32, cy: i32, dx: i32, dy: i32) -> GCell {
        let (lx, ly, ux, uy) = (cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2);
        GCell { lx, ly, ux, uy, dlx: lx, dly: ly, dux: ux, duy: uy, ..GCell::default() }
    }
    fn dx(&self) -> i32 {
        self.ux - self.lx
    }
    fn dy(&self) -> i32 {
        self.uy - self.ly
    }
    fn d_cx(&self) -> i32 {
        (self.dux + self.dlx) / 2
    }
    fn d_cy(&self) -> i32 {
        (self.duy + self.dly) / 2
    }
    fn d_dx(&self) -> i32 {
        self.dux - self.dlx
    }
    fn d_dy(&self) -> i32 {
        self.duy - self.dly
    }
    /// `isFiller`: not an instance.
    fn is_filler(&self) -> bool {
        self.inst.is_none()
    }
    fn is_instance(&self) -> bool {
        self.inst.is_some()
    }
    fn is_macro(&self) -> bool {
        self.inst.is_some() && self.macro_
    }
    fn is_std(&self) -> bool {
        self.inst.is_some() && !self.macro_
    }
    /// `setDensitySize`: about the density centre, halves truncated.
    fn set_density_size(&mut self, ddx: i32, ddy: i32) {
        let (cx, cy) = (self.d_cx(), self.d_cy());
        self.dlx = cx - ddx / 2;
        self.dly = cy - ddy / 2;
        self.dux = cx + ddx / 2;
        self.duy = cy + ddy / 2;
    }
}

/// `GPin`.
#[derive(Debug, Clone, Default)]
pub struct GPin {
    pub cx: i32,
    pub cy: i32,
    pub off_x: i32,
    pub off_y: i32,
    pub gcell: Option<usize>,
    has_min_x: bool,
    has_max_x: bool,
    has_min_y: bool,
    has_max_y: bool,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

/// `GNet`.
#[derive(Debug, Clone, Default)]
pub struct GNet {
    pub pins: Vec<usize>,
    lx: i32,
    ly: i32,
    ux: i32,
    uy: i32,
    min_x: f32,
    x_min_x: f32,
    max_x: f32,
    x_max_x: f32,
    min_y: f32,
    y_min_y: f32,
    max_y: f32,
    y_max_y: f32,
    /// `customWeight_`: 1 unless routability reweights the net.
    custom_weight: f32,
    /// `timingWeight_`: 1 unless timing-driven placement reweights the net.
    timing_weight: f32,
}

impl GNet {
    /// `GNet::getTotalWeight`: timing (1, no timing-driven mode) × custom.
    fn total_weight(&self) -> f32 {
        self.timing_weight * self.custom_weight
    }
    fn hpwl(&self) -> i64 {
        if self.ux < self.lx {
            return 0;
        }
        (i64::from(self.ux) - i64::from(self.lx)) + (i64::from(self.uy) - i64::from(self.ly))
    }
}

/// `Bin`.
#[derive(Debug, Clone, Default)]
pub struct Bin {
    pub lx: i32,
    pub ly: i32,
    pub ux: i32,
    pub uy: i32,
    pub target_density: f32,
    pub density: f32,
    pub field_x: f32,
    pub field_y: f32,
    pub phi: f32,
    pub non_place: i64,
    pub non_place_unscaled: i64,
    pub inst_placed: i64,
    pub inst_placed_unscaled: i64,
    pub filler: i64,
}

impl Bin {
    fn area(&self) -> i64 {
        i64::from(self.ux - self.lx) * i64::from(self.uy - self.ly)
    }
}

/// `BinGrid`.
#[derive(Debug, Clone, Default)]
pub struct BinGrid {
    pub lx: i32,
    pub ly: i32,
    pub ux: i32,
    pub uy: i32,
    pub cnt_x: i32,
    pub cnt_y: i32,
    pub size_x: f64,
    pub size_y: f64,
    pub bins: Vec<Bin>,
    pub overflow: i64,
    pub overflow_unscaled: i64,
}

impl BinGrid {
    fn density_idx_x(&self, g: &GCell) -> (i32, i32) {
        let lower = (f64::from(g.dlx - self.lx) / self.size_x) as i32;
        let upper = (f64::from(g.dux - self.lx) / self.size_x).ceil() as i32;
        (lower.max(0), upper.min(self.cnt_x))
    }
    fn density_idx_y(&self, g: &GCell) -> (i32, i32) {
        let lower = (f64::from(g.dly - self.ly) / self.size_y) as i32;
        let upper = (f64::from(g.duy - self.ly) / self.size_y).ceil() as i32;
        (lower.max(0), upper.min(self.cnt_y))
    }
    fn idx_x(&self, lx: i32, ux: i32) -> (i32, i32) {
        let lower = (f64::from(lx - self.lx) / self.size_x) as i32;
        let upper = (f64::from(ux - self.lx) / self.size_x).ceil() as i32;
        (lower.max(0), upper.min(self.cnt_x))
    }
    fn idx_y(&self, ly: i32, uy: i32) -> (i32, i32) {
        let lower = (f64::from(ly - self.ly) / self.size_y) as i32;
        let upper = (f64::from(uy - self.ly) / self.size_y).ceil() as i32;
        (lower.max(0), upper.min(self.cnt_y))
    }
}

/// `getOverlapDensityArea`: the overlap of a bin with a cell's density box, as a float product.
fn overlap_density_area(b: &Bin, c: &GCell) -> f32 {
    let (lx, ly) = (b.lx.max(c.dlx), b.ly.max(c.dly));
    let (ux, uy) = (b.ux.min(c.dux), b.uy.min(c.duy));
    if lx >= ux || ly >= uy {
        return 0.0;
    }
    (ux - lx) as f32 * (uy - ly) as f32
}

/// `fastExp`: `(1 + x/1024)^1024` by ten squarings.
pub fn fast_exp(x: f32) -> f32 {
    let mut e = 1.0f32 + x / 1024.0f32;
    for _ in 0..10 {
        e *= e;
    }
    e
}

/// `getDistance` (no IO pins): a float sum of squared differences in cell order, then
/// `sqrt(sum / (2.0 · n))` in double, returned as float.
/// `getDistance`: the root mean square coordinate difference, summed in float.
fn distance(a: &[FloatPoint], b: &[FloatPoint]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += (a[i].x - b[i].x) * (a[i].x - b[i].x);
        sum += (a[i].y - b[i].y) * (a[i].y - b[i].y);
    }
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    (f64::from(sum) / (2.0 * n as f64)).sqrt() as f32
}

/// `calculateBiVariateNormalCDF` (the `√2` a double). The error function is CORE-MATH's correctly
/// rounded `cr_erff` since the f11b4276 pin (OpenROAD #12388): at 4155ac31 it was the C library's
/// `erff`, whose last bit depends on the host's libm.
#[allow(clippy::too_many_arguments)]
fn bivariate_normal_cdf(mean_x: f32, mean_y: f32, sigma_x: f32, sigma_y: f32, lx: f32, ly: f32, ux: f32, uy: f32) -> f32 {
    let s2 = 2f64.sqrt();
    let x1 = (f64::from(mean_x - lx) / (s2 * f64::from(sigma_x))) as f32;
    let x2 = (f64::from(mean_x - ux) / (s2 * f64::from(sigma_x))) as f32;
    let y1 = (f64::from(mean_y - ly) / (s2 * f64::from(sigma_y))) as f32;
    let y2 = (f64::from(mean_y - uy) / (s2 * f64::from(sigma_y))) as f32;
    let erf = crate::core_math_erff::cr_erff;
    let s = erf(x1) * erf(y1) + erf(x2) * erf(y2) - erf(x1) * erf(y2) - erf(x2) * erf(y1);
    (0.25 * f64::from(s)) as f32
}

/// `NesterovPlace::isRoutabilityGplIter` (OpenROAD #12214, 3bd6bdedfb, in the f11b4276 pin): once
/// the routability snapshot is saved, while the overflow is above the routability end overflow OR a
/// routability pass is still pending. At 4155ac31 only the overflow test: the wait for the placement
/// to settle before a pending pass was not a routability iteration (no extra iteration, and timing-
/// driven could fire and have its repair discarded by the pending revert).
fn is_routability_gpl_iter(snapshot_saved: bool, routability_need: bool, overflow: f32, end_overflow: f32) -> bool {
    snapshot_saved && (routability_need || overflow > end_overflow)
}

/// The divergence snapshot's minimum HPWL after a non-virtual timing-driven pass: the pass's HPWL
/// at overflow 0.25 or under; above it, forgotten (`i64::MAX`, no minimum — OpenROAD #12068 in the
/// f11b4276 pin; at 4155ac31 the earlier minimum was kept).
fn td_min_hpwl(overflow: f32, hpwl: i64) -> (i64, bool) {
    if f64::from(overflow) <= 0.25 {
        (hpwl, true)
    } else {
        (i64::MAX, false)
    }
}

/// `nesterovUpdateStepLength`'s rule on (old step, coordinate distance, gradient distance) ->
/// (new step, accepted, diverged). A moved point whose gradients did not change (a sub-DBU step
/// leaves the integer-truncated gradients the same) keeps the step and is not accepted — checked
/// before the NaN/inf divergence test (OpenROAD #12064, in the f11b4276 pin; at 4155ac31 the 1/0
/// diverged). Else a NaN/inf new step diverges; a new step over 0.95 of the old (in double) is
/// taken, not accepted; one under 0.01 is clamped to 0.01, not accepted; else taken and accepted.
fn step_length_rule(old: f32, coordi: f32, grad: f32) -> (f32, bool, bool) {
    let new = coordi / grad;
    if grad == 0.0 && coordi > 0.0 {
        return (old, false, false);
    }
    if new.is_nan() || new.is_infinite() {
        return (old, false, true);
    }
    if f64::from(new) > f64::from(old) * 0.95 {
        return (new, false, false);
    }
    if f64::from(new) < 0.01 {
        return (0.01f64 as f32, false, false);
    }
    (new, true, false)
}

/// `FFT::init`'s x wavenumber (CPU backend, extended precision): `PI * i / binCntX`.
fn wavenumber_x(i: usize, nx: i32) -> f32 {
    ld::PI.times(Ld::from_f32(i as f32)).over(Ld::from_f32(nx as f32)).to_f32()
}

/// `CpuFftBackend`'s y wavenumber (extended precision): `PI * i / binCntY * binSizeX / binSizeY`,
/// in that order — both wavenumbers normalized by the x bin size (OpenROAD #12051, befc1d60d6 CPU /
/// d4cf0a7d83 GPU, in the f11b4276 pin). At 4155ac31 it was `* binSizeY / binSizeX`, the inverse;
/// square bins are unchanged, every other golden moves.
fn wavenumber_y(i: usize, ny: i32, bin_x: f32, bin_y: f32) -> f32 {
    ld::PI.times(Ld::from_f32(i as f32)).over(Ld::from_f32(ny as f32)).times(Ld::from_f32(bin_x)).over(Ld::from_f32(bin_y)).to_f32()
}

/// The FFT context: the bin grid's density, potential and field, and the solver's tables.
#[derive(Debug, Clone)]
struct Fft {
    nx: usize,
    ny: usize,
    density: Vec<f32>,
    phi: Vec<f32>,
    field_x: Vec<f32>,
    field_y: Vec<f32>,
    cs: Vec<f32>,
    ip: Vec<i32>,
    wx: Vec<f32>,
    wx2: Vec<f32>,
    wy: Vec<f32>,
    wy2: Vec<f32>,
}

impl Fft {
    /// The CPU backend's construction: the wavenumbers in extended precision.
    fn new(nx: i32, ny: i32, bin_x: f32, bin_y: f32) -> Fft {
        let (nxu, nyu) = (nx as usize, ny as usize);
        let mx = nx.max(ny);
        let mut f = Fft {
            nx: nxu,
            ny: nyu,
            density: vec![0.0; nxu * nyu],
            phi: vec![0.0; nxu * nyu],
            field_x: vec![0.0; nxu * nyu],
            field_y: vec![0.0; nxu * nyu],
            cs: vec![0.0; (mx * 3 / 2) as usize],
            ip: vec![0; (f64::from(mx).sqrt().round() as usize) + 2],
            wx: vec![0.0; nxu],
            wx2: vec![0.0; nxu],
            wy: vec![0.0; nyu],
            wy2: vec![0.0; nyu],
        };
        for i in 0..nxu {
            f.wx[i] = wavenumber_x(i, nx);
            f.wx2[i] = f.wx[i] * f.wx[i];
        }
        for i in 0..nyu {
            f.wy[i] = wavenumber_y(i, ny, bin_x, bin_y);
            f.wy2[i] = f.wy[i] * f.wy[i];
        }
        f
    }

    /// `CpuFftBackend::solve`: forward DCT, normalisation, the Poisson solve per wavenumber, then
    /// the inverse transforms of the potential and both field components.
    fn solve(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        ooura::ddct2d(nx, ny, -1, &mut self.density, &mut self.ip, &mut self.cs);
        for i in 1..nx {
            self.density[i * ny] = (f64::from(self.density[i * ny]) * 0.5) as f32;
        }
        for j in 1..ny {
            self.density[j] = (f64::from(self.density[j]) * 0.5) as f32;
        }
        let scale = 4.0 / nx as f64 / ny as f64;
        for v in self.density.iter_mut() {
            *v = (f64::from(*v) * scale) as f32;
        }
        for i in 0..nx {
            let (wx, wx2) = (self.wx[i], self.wx2[i]);
            for j in 0..ny {
                let (wy, wy2) = (self.wy[j], self.wy2[j]);
                let k = i * ny + j;
                let (p, ex, ey) = if i == 0 && j == 0 {
                    (0.0, 0.0, 0.0)
                } else {
                    let p = self.density[k] / (wx2 + wy2);
                    (p, p * wx, p * wy)
                };
                self.phi[k] = p;
                self.field_x[k] = ex;
                self.field_y[k] = ey;
            }
        }
        ooura::ddct2d(nx, ny, 1, &mut self.phi, &mut self.ip, &mut self.cs);
        ooura::ddsct2d(nx, ny, 1, &mut self.field_x, &mut self.ip, &mut self.cs);
        ooura::ddcst2d(nx, ny, 1, &mut self.field_y, &mut self.ip, &mut self.cs);
    }
}

/// One region's `NesterovBase`: its cells (indices into [`Nesterov::gcells`] — its placed
/// instances in its placer base's order, then its own fillers), its bin grid and density field,
/// and its descent state, every per-cell vector in `cells` order.
#[derive(Debug, Clone)]
pub struct Nb {
    pub cells: Vec<usize>,
    /// The region group's name; `None` for the top level.
    pub group: Option<String>,
    pub bg: BinGrid,
    fft: Fft,
    pub filler_dx: i32,
    pub filler_dy: i32,
    pub fillers: usize,
    pub target_density: f32,
    uniform_target_density: f32,
    white_space_area: i64,
    /// `movableArea_` and `totalFillerArea_`: what the target density allows, and its share left
    /// to the fillers.
    movable_area: i64,
    total_filler_area: i64,
    std_insts_area: i64,
    macro_insts_area: i64,
    non_place_insts_area: i64,
    /// The region's fixed instances and dummies, and the DBU — what `updateBinsNonPlaceArea`
    /// reads again when the target density changes.
    fixed: Vec<crate::placer_base::Instance>,
    dbu: i32,
    /// `removed_fillers_`: the fillers routability took out, with their state, in removal order.
    removed_fillers: Vec<RemovedFiller>,
    /// `io_`: the concurrent IO placer (`-place_ios`, the top level only).
    io: Option<IoState>,
    max_phi_coef: f32,
    max_phi_coef_changed: bool,
    cur_slp: Vec<FloatPoint>,
    cur_slp_wl: Vec<FloatPoint>,
    cur_slp_den: Vec<FloatPoint>,
    cur_slp_sum: Vec<FloatPoint>,
    next_slp: Vec<FloatPoint>,
    next_slp_wl: Vec<FloatPoint>,
    next_slp_den: Vec<FloatPoint>,
    next_slp_sum: Vec<FloatPoint>,
    prev_slp: Vec<FloatPoint>,
    prev_slp_wl: Vec<FloatPoint>,
    prev_slp_den: Vec<FloatPoint>,
    prev_slp_sum: Vec<FloatPoint>,
    cur: Vec<FloatPoint>,
    next: Vec<FloatPoint>,
    snapshot: Vec<FloatPoint>,
    snapshot_slp: Vec<FloatPoint>,
    snapshot_slp_sum: Vec<FloatPoint>,
    snapshot_prev_slp_sum: Vec<FloatPoint>,
    snapshot_density_penalty: f32,
    snapshot_step_length: f32,
    pub step_length: f32,
    pub density_penalty: f32,
    wl_grad_sum: f32,
    density_grad_sum: f32,
    pub sum_overflow: f32,
    pub sum_overflow_unscaled: f32,
    base_wl_coef_nb: f32,
    prev_hpwl: i64,
    prev_reported_hpwl: i64,
    prev_reported_overflow_unscaled: f32,
    min_sum_overflow: f32,
    hpwl_with_min_sum_overflow: f32,
    coordi_distance: f32,
    /// `peak_coordi_distance_`: the largest step distance seen — `isSettled` compares against it.
    peak_coordi_distance: f32,
    /// `reprint_iter_header_`: the progress header again at the next reported row (after a
    /// routability pass).
    reprint_header: bool,
    is_converged: bool,
    is_diverged: bool,
    /// `generator_`: the region's own mt19937 (seed `initialPlacePerturbationSeed`), drawn first by
    /// the constructor's perturbation, then by `redistributeFillerCells`.
    generator: Mt19937,
}

impl Nb {
    /// The per-cell vectors, in `RemovedFillerState`'s order.
    fn per_cell(&mut self) -> [&mut Vec<FloatPoint>; 14] {
        [
            &mut self.cur_slp,
            &mut self.cur_slp_wl,
            &mut self.cur_slp_den,
            &mut self.cur_slp_sum,
            &mut self.next_slp,
            &mut self.next_slp_wl,
            &mut self.next_slp_den,
            &mut self.next_slp_sum,
            &mut self.prev_slp,
            &mut self.prev_slp_wl,
            &mut self.prev_slp_den,
            &mut self.prev_slp_sum,
            &mut self.cur,
            &mut self.next,
        ]
    }

    /// `NesterovBase::resetMinSumOverflow`: the divergence tests' memory forgotten — the minimum
    /// overflow and the HPWL it had, and (OpenROAD #12068, 709551cfaf / 863d566467, in the
    /// f11b4276 pin) the last reported overflow and HPWL the between-reports test compares against.
    fn reset_min_sum_overflow(&mut self) {
        self.min_sum_overflow = 1e30;
        self.hpwl_with_min_sum_overflow = 1e30;
        self.prev_reported_overflow_unscaled = 0.0;
        self.prev_reported_hpwl = 0;
    }

    fn snapshots(&mut self) -> [&mut Vec<FloatPoint>; 4] {
        [&mut self.snapshot, &mut self.snapshot_slp, &mut self.snapshot_slp_sum, &mut self.snapshot_prev_slp_sum]
    }

    /// `destroyFillerGCell`: the cell at `i` swapped with the last and popped — the cell list and
    /// every per-cell vector alike (`swapAndPopParallelVectors`).
    fn swap_pop(&mut self, i: usize) -> RemovedFiller {
        let cell = self.cells.swap_remove(i);
        let mut vals = [FloatPoint::default(); 14];
        for (v, slot) in self.per_cell().into_iter().zip(vals.iter_mut()) {
            *slot = v.swap_remove(i);
        }
        let snapshot = if self.snapshot.len() > i {
            let mut s = [FloatPoint::default(); 4];
            for (v, slot) in self.snapshots().into_iter().zip(s.iter_mut()) {
                *slot = v.swap_remove(i);
            }
            Some(s)
        } else {
            None
        };
        RemovedFiller { cell, vals, snapshot }
    }

    /// `NesterovBase::createCbkGCell`: the cell appended, every per-cell vector with it (the
    /// snapshot vectors only when they are as long as the others).
    fn append_cell(&mut self, gi: usize) {
        let grow_snapshot = self.snapshot.len() == self.cur_slp.len();
        self.cells.push(gi);
        for v in self.per_cell() {
            v.push(FloatPoint::default());
        }
        if grow_snapshot {
            for v in self.snapshots() {
                v.push(FloatPoint::default());
            }
        }
    }

    /// `NesterovBase::destroyCbkGCell`: the cell at `i` swapped with the last and popped, with
    /// every per-cell vector (`swapAndPopParallelVectors`: the snapshot vectors only when they are
    /// as long as the others).
    fn destroy_cell(&mut self, i: usize) {
        if self.cur_slp.len() == self.snapshot.len() {
            for v in self.snapshots() {
                v.swap_remove(i);
            }
        }
        for v in self.per_cell() {
            v.swap_remove(i);
        }
        self.cells.swap_remove(i);
    }

    /// `restoreRemovedFillers`' per filler: appended, with its values (`appendParallelVectors`
    /// grows the snapshot vectors only when they are as long as the others).
    fn push_back(&mut self, f: &RemovedFiller) {
        let grow_snapshot = self.snapshot.len() == self.cur_slp.len();
        self.cells.push(f.cell);
        for (v, &x) in self.per_cell().into_iter().zip(f.vals.iter()) {
            v.push(x);
        }
        if grow_snapshot {
            let s = f.snapshot.unwrap_or_default();
            for (v, &x) in self.snapshots().into_iter().zip(s.iter()) {
                v.push(x);
            }
        }
    }

    fn new(base: &Base, group: Option<String>, o: &Opts) -> Nb {
        Nb {
            cells: vec![],
            group,
            bg: BinGrid::default(),
            fft: Fft::new(1, 1, 1.0, 1.0),
            filler_dx: 0,
            filler_dy: 0,
            fillers: 0,
            target_density: 0.0,
            uniform_target_density: 0.0,
            movable_area: 0,
            total_filler_area: 0,
            fixed: vec![],
            dbu: 0,
            removed_fillers: vec![],
            io: None,
            white_space_area: 0,
            std_insts_area: base.std_insts_area,
            macro_insts_area: base.macro_insts_area,
            non_place_insts_area: base.non_place_insts_area,
            max_phi_coef: o.max_phi_coef,
            max_phi_coef_changed: false,
            cur_slp: vec![],
            cur_slp_wl: vec![],
            cur_slp_den: vec![],
            cur_slp_sum: vec![],
            next_slp: vec![],
            next_slp_wl: vec![],
            next_slp_den: vec![],
            next_slp_sum: vec![],
            prev_slp: vec![],
            prev_slp_wl: vec![],
            prev_slp_den: vec![],
            prev_slp_sum: vec![],
            cur: vec![],
            next: vec![],
            snapshot: vec![],
            snapshot_slp: vec![],
            snapshot_slp_sum: vec![],
            snapshot_prev_slp_sum: vec![],
            snapshot_density_penalty: 0.0,
            snapshot_step_length: 0.0,
            step_length: 0.0,
            density_penalty: 0.0,
            wl_grad_sum: 0.0,
            density_grad_sum: 0.0,
            sum_overflow: 0.0,
            sum_overflow_unscaled: 0.0,
            base_wl_coef_nb: 0.0,
            prev_hpwl: 0,
            prev_reported_hpwl: 0,
            prev_reported_overflow_unscaled: 0.0,
            min_sum_overflow: 1e30,
            hpwl_with_min_sum_overflow: 1e30,
            coordi_distance: 0.0,
            peak_coordi_distance: 0.0,
            reprint_header: false,
            is_converged: false,
            is_diverged: false,
            generator: Mt19937::new(o.seed as u32),
        }
    }
}

/// The placer's whole Nesterov state: `NesterovBaseCommon` (every placed instance's cell, the pins
/// and nets — then each region's fillers, appended), the regions' `NesterovBase`s, and
/// `RemovedFillerState`: a filler routability took out — its cell and its value in every
/// per-cell vector, for `restoreRemovedFillers` to put back.
#[derive(Debug, Clone)]
struct RemovedFiller {
    cell: usize,
    vals: [FloatPoint; 14],
    snapshot: Option<[FloatPoint; 4]>,
}

/// `NesterovPlace`'s loop variables.
#[derive(Debug, Clone)]
pub struct Nesterov {
    pub o: Opts,
    pub gcells: Vec<GCell>,
    pub gpins: Vec<GPin>,
    pub gnets: Vec<GNet>,
    /// Each pin's net (`GPin::getGNet`).
    pin_net: Vec<usize>,
    pub nbs: Vec<Nb>,
    // NesterovPlace.
    wl_coef_x: f32,
    wl_coef_y: f32,
    base_wl_coef: f32,
    recursion_wl: i32,
    recursion_init_slp: i32,
    initial_prev_coordi_update_coef: f32,
    reference_hpwl: f32,
    max_iter: i32,
    average_overflow: f32,
    average_overflow_unscaled: f32,
    min_hpwl: i64,
    is_min_hpwl: bool,
    /// The overflow and iteration of the placement `min_hpwl` was measured on (OpenROAD #12297);
    /// copied to the snapshot's only when the snapshot is saved.
    min_hpwl_overflow: f32,
    min_hpwl_iter: i32,
    diverge_snapshot_iter: i32,
    diverge_snapshot_overflow: f32,
    /// `overflow_update_is_stale_` / `last_overflow_iter_`: whether `average_overflow_unscaled`
    /// still describes the placement (not after a revert, nor at a loop's start), and the
    /// iteration of the last update ([`Nesterov::final_overflow`]).
    overflow_update_is_stale: bool,
    last_overflow_iter: i32,
    /// How the last loop stopped (`PlaceResult::stop`).
    pub last_stop: PlaceStop,
    /// `routability_settle_wait_start_iter_`: the iteration routability's end began waiting for
    /// the cells to settle, -1 when not waiting.
    routability_settle_wait_start_iter: i32,
    num_region_diverged: i32,
    diverge: Option<(u32, &'static str)>,
    /// `allow_divergence_recovery_`: a divergence warns and the loop returns, instead of an
    /// error (incremental placement's first pass only).
    allow_divergence_recovery: bool,
    /// `incremental_penalty_guard_requested_`: the next loop runs the density-penalty guard.
    incremental_penalty_guard_requested: bool,
    /// `reset_nesterov_momentum_`: a timing-driven pass changed the netlist; the next iteration
    /// starts its momentum again.
    reset_nesterov_momentum: bool,
    /// `is_routability_need_`.
    routability_need: bool,
    /// `minRcCellSize_`: each standard instance cell's size at the minimum congestion so far.
    min_rc_cell_size: Vec<(i32, i32)>,
    /// `-place_ios`: each port's pin (`dbToNb(bterm)`), by port name.
    port_gpin: std::collections::HashMap<String, usize>,
    /// Each pin's identity — an instance's terminal or a port — what a netlist edit's re-read
    /// finds it by (`fixPointers`).
    pin_keys: Vec<PinKey>,
    /// The terminal names [`PinKey`] refers to.
    terms: TermNames,
}

/// A pin's identity across netlist edits.
///
/// 🔑 A terminal is its instance and its NAME, not its place among the instance's terminals: a
/// master swap keeps each `dbITerm`, matches it to the new master's terminal by name and then
/// sorts the instance's terminals in the new master's order (`dbInst::swapMaster`). By place, a
/// resized cell whose masters list their pins differently had its pins exchanged — a supply
/// terminal taken for a signal pin.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PinKey {
    /// The instance (its index in the design as it stands, [`GONE`] once it is removed) and the
    /// terminal's name ([`TermNames`]).
    Inst(u32, u32),
    Port(String),
}

/// The instance of a [`PinKey`] whose instance was removed.
const GONE: u32 = u32::MAX;

/// Terminal names, each held once (a library's masters have few between them).
#[derive(Debug, Clone, Default)]
struct TermNames(HashMap<String, u32>);

impl TermNames {
    fn id(&mut self, name: &str) -> u32 {
        if let Some(&i) = self.0.get(name) {
            return i;
        }
        let i = self.0.len() as u32;
        self.0.insert(name.to_string(), i);
        i
    }
}

/// `fixPointers`' terminal map over the instances' pins: (instance, terminal name) to pin, after
/// `keys` are moved from the old design's instances to the new design's (`to_new`).
fn rekey_pins(keys: &mut [PinKey], to_new: &[u32]) -> HashMap<(u32, u32), usize> {
    let mut ix = HashMap::with_capacity(keys.len());
    for (p, key) in keys.iter_mut().enumerate() {
        if let PinKey::Inst(i, t) = key {
            if *i != GONE {
                *i = to_new[*i as usize];
            }
            if *i != GONE {
                ix.insert((*i, *t), p);
            }
        }
    }
    ix
}

/// A float point vector's FNV-1a (x then y, each little-endian) — the reference probe's.
fn fnv_points(v: &[FloatPoint]) -> u64 {
    let mut h = FNV0;
    for p in v {
        h = fnv(&p.x.to_le_bytes(), h);
        h = fnv(&p.y.to_le_bytes(), h);
    }
    h
}

/// The seed every probe hash starts from, as the reference's instruments write it
/// (`1469598103934665603ULL`, one digit short of the standard FNV-1a offset basis).
pub const FNV0: u64 = 1469598103934665603;

fn fnv(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// `roundDownToPowerOfTwo`.
fn round_down_to_power_of_two(mut x: u32) -> u32 {
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    x ^ (x >> 1)
}

fn dbu_area(d: &Design, a: f64) -> f64 {
    a / (f64::from(d.dbu) * f64::from(d.dbu))
}

/// `NesterovBaseCommon` then each placer base's `NesterovBase` (`Replace::initNesterovPlace`, up
/// to the placer): one cell per placed instance of the whole design, pins and nets; then per
/// region its fillers, its perturbation, its bin grid, its FFT, its density sizes.
pub fn init_nesterov_place(log: &mut Log, d: &Design, c: &mut Common, ip: &mut Ip, bases: &[Base], o: &Opts) -> Res<Nesterov> {
    // NesterovBaseCommon: the placement clusters first, each ONE cell of its instances; then one
    // cell per other placed instance; pins and nets as the placer holds them.
    let mut gcells: Vec<GCell> = Vec::new();
    let mut inst_cell = vec![None; c.insts.len()];
    let mut pb_of = vec![None; d.insts.len()];
    for (i, inst) in c.insts.iter().enumerate() {
        if let Some(k) = inst.db {
            pb_of[k] = Some(i);
        }
    }
    for cl in &d.clusters {
        let mut members = Vec::with_capacity(cl.len());
        for &k in cl {
            match pb_of[k] {
                Some(i) if !c.insts[i].fixed => members.push(i),
                _ => return refuse("a placement cluster holding an instance the placer does not move is not modelled"),
            }
        }
        if members.iter().any(|&m| inst_cell[m].is_some()) {
            return refuse("an instance in two placement clusters is not modelled");
        }
        let gi = gcells.len();
        for &m in &members {
            inst_cell[m] = Some(gi);
        }
        let first = &c.insts[members[0]];
        let (lx, ly, ux, uy) = cluster_box(c, &members, d);
        let locked = members.iter().any(|&m| c.insts[m].locked);
        let pins = members.iter().flat_map(|&m| ip.inst_pins[m].iter().copied()).collect();
        gcells.push(GCell { inst: Some(members[0]), macro_: first.macro_, lx, ly, ux, uy, dlx: lx, dly: ly, dux: ux, duy: uy, locked, pins, members, ..GCell::default() });
    }
    for &k in &ip.place {
        if inst_cell[k].is_some() {
            continue;
        }
        let i = &c.insts[k];
        inst_cell[k] = Some(gcells.len());
        gcells.push(GCell { inst: Some(k), macro_: i.macro_, lx: i.lx, ly: i.ly, ux: i.ux, uy: i.uy, dlx: i.lx, dly: i.ly, dux: i.ux, duy: i.uy, locked: i.locked, ..GCell::default() });
    }
    let gpins: Vec<GPin> = ip.pins.iter().map(|p| GPin { cx: p.cx, cy: p.cy, off_x: p.off_x, off_y: p.off_y, gcell: p.inst.and_then(|k| inst_cell[k]), ..GPin::default() }).collect();
    for (k, pins) in ip.inst_pins.iter().enumerate() {
        if let Some(g) = inst_cell[k] {
            if gcells[g].members.is_empty() {
                gcells[g].pins = pins.clone();
            }
        }
    }
    let gnets: Vec<GNet> = ip.net_pins.iter().map(|p| GNet { pins: p.clone(), custom_weight: 1.0, timing_weight: 1.0, ..GNet::default() }).collect();
    let mut pin_net = vec![0usize; ip.pins.len()];
    for (n, pins) in ip.net_pins.iter().enumerate() {
        for &p in pins {
            pin_net[p] = n;
        }
    }
    // Every base's placed instances are cells of the common set (`pbToNb`).
    if bases.iter().any(|b| b.place_insts.iter().any(|&k| inst_cell[k].is_none())) {
        return refuse("a placer region holding an instance outside the common placed set is not modelled");
    }
    let mut np = Nesterov {
        o: o.clone(),
        gcells,
        gpins,
        gnets,
        pin_net,
        nbs: Vec::new(),
        wl_coef_x: 0.0,
        wl_coef_y: 0.0,
        base_wl_coef: 0.0,
        recursion_wl: 0,
        recursion_init_slp: 0,
        initial_prev_coordi_update_coef: 100.0,
        reference_hpwl: 0.0,
        max_iter: o.max_iter,
        average_overflow: 0.0,
        average_overflow_unscaled: 0.0,
        min_hpwl: i64::MAX,
        is_min_hpwl: false,
        min_hpwl_overflow: 0.0,
        min_hpwl_iter: 0,
        diverge_snapshot_iter: 0,
        diverge_snapshot_overflow: 0.0,
        overflow_update_is_stale: true,
        last_overflow_iter: 0,
        last_stop: PlaceStop::NotRun,
        routability_settle_wait_start_iter: -1,
        num_region_diverged: 0,
        diverge: None,
        allow_divergence_recovery: false,
        incremental_penalty_guard_requested: false,
        reset_nesterov_momentum: false,
        routability_need: true,
        min_rc_cell_size: vec![],
        port_gpin: std::collections::HashMap::new(),
        pin_keys: Vec::new(),
        terms: TermNames::default(),
    };
    // the pins in `PlacerBaseCommon`'s order: each net's terminals, then its ports
    for (n, &(k, _)) in c.nets.iter().enumerate() {
        let net = &d.nets[k];
        for t in &net.iterms {
            let term = np.terms.id(&t.mterm);
            np.pin_keys.push(PinKey::Inst(t.inst as u32, term));
        }
        if ip.net_pins[n].len() == net.iterms.len() + net.bterms.len() {
            for b in &net.bterms {
                np.pin_keys.push(PinKey::Port(b.name.clone()));
            }
        }
    }
    if o.place_ios {
        // each net's port pins follow its terminals in the net's order
        for (n, &(k, _)) in c.nets.iter().enumerate() {
            let ports = ip.net_pins[n].iter().copied().filter(|&p| ip.pins[p].port);
            for (p, port) in ports.zip(&d.nets[k].bterms) {
                np.port_gpin.insert(port.name.clone(), p);
            }
        }
    }
    for base in bases {
        let nb = nesterov_base(log, d, c, ip, base, &inst_cell, &mut np)?;
        np.nbs.push(nb);
    }
    if o.place_ios {
        init_io_pin_place(log, d, &mut np)?;
    }
    Ok(np)
}

/// `NesterovBase::NesterovBase`: the fillers first (their size from this region's instances),
/// then the region's instances perturbed in its own order with its own generator, its cells (the
/// instances, then the fillers), the bin grid over the region, the FFT, the density sizes.
fn nesterov_base(log: &mut Log, d: &Design, c: &mut Common, ip: &mut Ip, base: &Base, inst_cell: &[Option<usize>], np: &mut Nesterov) -> Res<Nb> {
    let group = base.group.map(|g| d.groups[g].name.clone());
    log.info("GPL", 33, format!("---- Initialize Nesterov Region: {}", group.as_deref().unwrap_or("Top-level")));
    let mut nb = Nb::new(base, group, &np.o);
    let fillers = init_filler_gcells(log, d, c, base, &mut nb, &np.o)?;
    perturb_place_insts(d, c, ip, base, inst_cell, &mut np.gcells, &np.o, &mut nb.generator);
    nb.fillers = fillers.len();
    // a cluster is added where its first instance comes in the region's order
    nb.cells = base.place_insts.iter().filter_map(|&k| {
        let gi = inst_cell[k].expect("checked");
        np.gcells[gi].members.first().is_none_or(|&m| m == k).then_some(gi)
    }).collect();
    for f in fillers {
        nb.cells.push(np.gcells.len());
        np.gcells.push(f);
    }
    init_bins(log, d, c, base, &mut nb, &np.o);
    nb.fft = Fft::new(nb.bg.cnt_x, nb.bg.cnt_y, nb.bg.size_x as f32, nb.bg.size_y as f32);
    update_density_size(&mut np.gcells, &nb);
    probe_init(log, &np.gcells, &nb);
    Ok(nb)
}

/// `IoPinBase` (`-place_ios`, the top level only): the movable ports, solved apart from the
/// Nesterov cells. Per IO index its port and GPin, its pin size, its `up:` box (when it has one)
/// or its edge locus, its mirror pairing; the pin placer's slots per edge and as one ring; the
/// previous / current / next positions and the routability snapshot; where each pin was last
/// written.
#[derive(Debug, Clone)]
pub struct IoState {
    die: Die,
    names: Vec<String>,
    /// Each pin's GPin; `None` for a port on a net the placer leaves out (a reset net, say),
    /// which is placed all the same but owns no GPin (`dbToNb` gives null).
    gpins: Vec<Option<usize>>,
    pin_size: Vec<(i32, i32)>,
    boxes: Vec<Option<(i32, i32, i32, i32)>>,
    segs: Vec<Vec<Seg>>,
    free: Vec<Seg>,
    follower: Vec<Option<usize>>,
    is_follower: Vec<bool>,
    pairs: Vec<(usize, usize)>,
    /// `edge_slots_` / `edge_slot_layers_`: per edge (left, right, bottom, top) its free slot
    /// coordinates, sorted, each with its layer and that layer's width.
    edge_slots: [Vec<f32>; 4],
    edge_slot_layers: [Vec<(String, i32)>; 4],
    /// `axis_slots_`: the slot coordinates free on both the left and right (0) or bottom and top
    /// (1) edges.
    axis_slots: [Vec<f32>; 2],
    /// `slot_ring_` (bottom, right, top, left; the top and left descending) and where each
    /// edge's run starts in it.
    ring: Vec<(io_pins::Edge, f32)>,
    ring_begin: [usize; 4],
    prev: Vec<FloatPoint>,
    cur: Vec<FloatPoint>,
    next: Vec<FloatPoint>,
    snapshot: Vec<FloatPoint>,
    last: Vec<(i32, i32)>,
    last_layer: Vec<Option<String>>,
    top: Option<(String, i32, i32, i32)>,
    /// The `VYGIO|NEXT` probe's call count.
    next_calls: i32,
}

/// `IoPinBase::Iterate`: which positions the GPins take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoIterate {
    Prev,
    Cur,
    Next,
}

const RING_ORDER: [io_pins::Edge; 4] = [io_pins::Edge::Bottom, io_pins::Edge::Right, io_pins::Edge::Top, io_pins::Edge::Left];

/// `DieEdge` as an index: left, right, bottom, top.
fn edge_ix(e: io_pins::Edge) -> usize {
    e.index()
}

/// `ringAscends`: the bottom and right runs go up the ring with their coordinate.
fn ring_ascends(e: io_pins::Edge) -> bool {
    matches!(e, io_pins::Edge::Bottom | io_pins::Edge::Right)
}

/// FNV-1a 64 over each point's x then y bits (the `VYGIO` probes).
fn fnv_io_points(v: &[FloatPoint]) -> u64 {
    let mut h: u64 = FNV0;
    for p in v {
        for b in p.x.to_le_bytes().into_iter().chain(p.y.to_le_bytes()) {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    h
}

impl IoState {
    /// `locus`: the pin's constraint segments, else the free perimeter.
    fn locus(&self, i: usize) -> &[Seg] {
        if self.segs[i].is_empty() {
            &self.free
        } else {
            &self.segs[i]
        }
    }

    fn is_master(&self, i: usize) -> bool {
        self.follower[i].is_some()
    }

    /// `project`: an `up:` box clamps; otherwise the nearest point of the locus — `(0, 0)` when it
    /// is empty, as the reference's default `FloatPoint`.
    fn project(&self, i: usize, x: f32, y: f32) -> (f32, f32) {
        if let Some((x0, y0, x1, y1)) = self.boxes[i] {
            return (x.clamp(x0 as f32, x1 as f32), y.clamp(y0 as f32, y1 as f32));
        }
        io_pins::nearest(&self.die, self.locus(i), x, y).map_or((0.0, 0.0), |(_, p)| p)
    }

    /// `edgeOnLocus`: the edge of the locus segment nearest the point.
    fn edge_on_locus(&self, i: usize, x: f32, y: f32) -> io_pins::Edge {
        io_pins::nearest(&self.die, self.locus(i), x, y).expect("a pin with a locus").0.edge
    }

    /// `mirrorOf` (ppl `getMirroredPosition`): reflected across the die on the axis of the edge
    /// the master's own locus puts the point on.
    fn mirror_of(&self, master: usize, p: FloatPoint) -> FloatPoint {
        let mut r = p;
        match self.edge_on_locus(master, p.x, p.y) {
            io_pins::Edge::Left => r.x = self.die.ux,
            io_pins::Edge::Right => r.x = self.die.lx,
            io_pins::Edge::Bottom => r.y = self.die.uy,
            io_pins::Edge::Top => r.y = self.die.ly,
        }
        r
    }

    /// `applyMirrorConstraints`: each follower its master's reflection, in pair order.
    fn apply_mirror(&self, coords: &mut [FloatPoint]) {
        for &(m, f) in &self.pairs {
            coords[f] = self.mirror_of(m, coords[m]);
        }
    }

    /// `netBoxes`: the box of every OTHER pin on the pin's net (its total weight), then — for a
    /// master — its follower's, measured at the reflection.
    fn net_boxes(&self, i: usize, gnets: &[GNet], gpins: &[GPin], pin_net: &[usize]) -> Vec<(f32, f32, f32, f32, f32, bool)> {
        let mut out = Vec::new();
        let mut collect = |own: Option<usize>, mirrored: bool| {
            let Some(own) = own else { return };
            let net = &gnets[pin_net[own]];
            let (mut lx, mut ly, mut ux, mut uy) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for &p in &net.pins {
                if p == own {
                    continue;
                }
                let (x, y) = (gpins[p].cx as f32, gpins[p].cy as f32);
                lx = lx.min(x);
                ly = ly.min(y);
                ux = ux.max(x);
                uy = uy.max(y);
            }
            if lx <= ux {
                out.push((lx, ly, ux, uy, net.total_weight(), mirrored));
            }
        };
        collect(self.gpins[i], false);
        if let Some(f) = self.follower[i] {
            collect(self.gpins[f], true);
        }
        out
    }

    /// `cost`: the weighted HPWL of the pin's net boxes with it at `q` (a follower's at the
    /// reflection), in double.
    fn cost(&self, i: usize, boxes: &[(f32, f32, f32, f32, f32, bool)], q: FloatPoint) -> f64 {
        let m = if self.is_master(i) { self.mirror_of(i, q) } else { q };
        let mut c = 0.0f64;
        for &(lx, ly, ux, uy, w, mirrored) in boxes {
            let p = if mirrored { m } else { q };
            // float arithmetic, accumulated in double
            c += f64::from(w * (ux.max(p.x) - lx.min(p.x) + uy.max(p.y) - ly.min(p.y)));
        }
        c
    }

    /// `optimum`: the cheapest legal point for the pin — every candidate x (its own, both far
    /// ends, each box's two sides) projected with the y at the same place in the y list onto
    /// each locus segment (a box locus: every x with every y, clamped). Ties within a relative
    /// 1e-6 go to the nearer point, in Manhattan distance from where it is.
    fn optimum(&self, i: usize, cur: FloatPoint, gnets: &[GNet], gpins: &[GPin], pin_net: &[usize]) -> FloatPoint {
        let boxes = self.net_boxes(i, gnets, gpins, pin_net);
        if boxes.is_empty() {
            return cur;
        }
        let mut best = cur;
        let (mut best_cost, mut best_dist) = (f64::MAX, f64::MAX);
        let mut consider = |q: FloatPoint| {
            let c = self.cost(i, &boxes, q);
            let d = f64::from((q.x - cur.x).abs() + (q.y - cur.y).abs());
            let tol = 1e-6 * 1f64.max(best_cost.abs());
            if c < best_cost - tol || (c <= best_cost + tol && d < best_dist) {
                best_cost = c;
                best_dist = d;
                best = q;
            }
        };
        const FAR: f32 = 1e30;
        let mut xs = vec![cur.x, -FAR, FAR];
        let mut ys = vec![cur.y, -FAR, FAR];
        for &(lx, ly, ux, uy, _, _) in &boxes {
            xs.extend([lx, ux]);
            ys.extend([ly, uy]);
        }
        if self.boxes[i].is_some() {
            for &x in &xs {
                for &y in &ys {
                    let (px, py) = self.project(i, x, y);
                    consider(FloatPoint::new(px, py));
                }
            }
            return best;
        }
        for s in self.locus(i) {
            for k in 0..xs.len() {
                let (px, py) = io_pins::project_onto(&self.die, s, xs[k], ys[k]);
                consider(FloatPoint::new(px, py));
            }
        }
        best
    }

    /// `ringIndexAt`: an edge coordinate as a fractional index on the ring.
    fn ring_index_at(&self, e: io_pins::Edge, pos: f32) -> f32 {
        let slots = &self.edge_slots[edge_ix(e)];
        let k = io_pins::slot_index_at(slots, pos);
        self.ring_begin[edge_ix(e)] as f32 + if ring_ascends(e) { k } else { (slots.len() - 1) as f32 - k }
    }

    /// `ringPointAt`: the point at a fractional ring index (one lap off either end wraps) —
    /// along an edge between its slots; between two edges, the nearer corner slot.
    fn ring_point_at(&self, ring: &[(io_pins::Edge, f32)], mut r: f32) -> (f32, f32) {
        let n = ring.len() as i32;
        if r < 0.0 {
            r += n as f32;
        } else if r >= n as f32 {
            r -= n as f32;
        }
        let g = r.clamp(0.0, (n - 1) as f32);
        let mut i = g as i32;
        let mut pos = ring[i as usize].1;
        if i + 1 < n {
            if ring[i as usize + 1].0 == ring[i as usize].0 {
                pos += (g - i as f32) * (ring[i as usize + 1].1 - pos);
            } else if g - i as f32 >= 0.5 {
                i += 1;
                pos = ring[i as usize].1;
            }
        }
        io_pins::project_onto(&self.die, &Seg { edge: ring[i as usize].0, lo: pos, hi: pos }, pos, pos)
    }

    /// `separate`: the pins that are not mirrored, spread one slot apart around the ring of
    /// slots their mirrored neighbours leave free.
    fn separate(&self, coords: &mut [FloatPoint]) {
        let n = self.names.len();
        let mut ring_index = vec![-1.0f32; n];
        for (i, ri) in ring_index.iter_mut().enumerate() {
            if self.boxes[i].is_some() {
                continue;
            }
            let p = coords[i];
            let e = self.edge_on_locus(i, p.x, p.y);
            if !self.edge_slots[edge_ix(e)].is_empty() {
                *ri = self.ring_index_at(e, if e.horizontal() { p.x } else { p.y });
            }
        }
        let mut taken = vec![false; self.ring.len()];
        for i in 0..n {
            if (self.is_master(i) || self.is_follower[i]) && ring_index[i] >= 0.0 {
                taken[ring_index[i].round() as usize] = true;
            }
        }
        let mut free_index = Vec::new();
        let mut free_ring = Vec::new();
        for (k, &t) in taken.iter().enumerate() {
            if !t {
                free_index.push(k as f32);
                free_ring.push(self.ring[k]);
            }
        }
        if free_ring.is_empty() {
            return;
        }
        let mut pins: Vec<(f32, usize)> = Vec::new();
        for (i, &ri) in ring_index.iter().enumerate() {
            if self.is_master(i) || self.is_follower[i] || ri < 0.0 {
                continue;
            }
            pins.push((io_pins::slot_index_at(&free_index, ri), i));
        }
        if pins.is_empty() {
            return;
        }
        let total = free_ring.len() as i32;
        pins.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let origin = io_pins::unroll_ring_at_widest_gap(&mut pins, total);
        let fit = io_pins::fit_spacing(&pins, origin, total);
        for (r, &(_, i)) in pins.iter().enumerate() {
            let p = self.ring_point_at(&free_ring, fit[r]);
            let (x, y) = self.project(i, p.0, p.1);
            coords[i] = FloatPoint::new(x, y);
        }
    }

    /// `separateMirrored`: the masters spread one slot apart over the slots free on both edges of
    /// their axis.
    fn separate_mirrored(&self, coords: &mut [FloatPoint]) {
        let mut axis_pins: [Vec<(f32, usize)>; 2] = Default::default();
        for i in 0..self.names.len() {
            if !self.is_master(i) {
                continue;
            }
            let p = coords[i];
            let horizontal = self.edge_on_locus(i, p.x, p.y).horizontal();
            let slots = &self.axis_slots[usize::from(horizontal)];
            if !slots.is_empty() {
                axis_pins[usize::from(horizontal)].push((io_pins::slot_index_at(slots, if horizontal { p.x } else { p.y }), i));
            }
        }
        for horizontal in [false, true] {
            let pins = &mut axis_pins[usize::from(horizontal)];
            if pins.is_empty() {
                continue;
            }
            let slots = &self.axis_slots[usize::from(horizontal)];
            pins.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
            let fit = io_pins::fit_spacing(pins, 0.0, slots.len() as i32);
            for (r, &(_, i)) in pins.iter().enumerate() {
                let pos = io_pins::slot_coordinate_at(slots, fit[r]);
                let at = coords[i];
                let (x, y) = self.project(i, if horizontal { pos } else { at.x }, if horizontal { at.y } else { pos });
                coords[i] = FloatPoint::new(x, y);
            }
        }
    }

    /// `computeNext`: each pin's optimum (a follower stays, its master moves it), the mirrored
    /// masters spread and their followers reflected, then the rest spread on the ring.
    fn compute_next(&mut self, log: &mut Log, gnets: &[GNet], gpins: &[GPin], pin_net: &[usize]) {
        let n = self.names.len();
        for i in 0..n {
            self.next[i] = if self.is_follower[i] { self.cur[i] } else { self.optimum(i, self.cur[i], gnets, gpins, pin_net) };
        }
        let opt = self.next.clone();
        let mut next = std::mem::take(&mut self.next);
        if !self.pairs.is_empty() {
            self.separate_mirrored(&mut next);
            self.apply_mirror(&mut next);
        }
        self.separate(&mut next);
        self.next = next;
        self.next_calls += 1;
        log.trace(format!("VYGIO|NEXT|{}|{:016x}|{:016x}|{:016x}", self.next_calls, fnv_io_points(&self.cur), fnv_io_points(&opt), fnv_io_points(&self.next)));
    }

    /// `commitNext`: previous <- current <- next.
    fn commit_next(&mut self, log: &mut Log, iter: i32) {
        std::mem::swap(&mut self.prev, &mut self.cur);
        std::mem::swap(&mut self.cur, &mut self.next);
        log.trace(format!("VYGIO|COMMIT|{iter}|{:016x}", fnv_io_points(&self.cur)));
    }

    fn save_snapshot(&mut self, log: &mut Log) {
        self.snapshot = self.cur.clone();
        log.trace(format!("VYGIO|SNAP|{:016x}", fnv_io_points(&self.cur)));
    }

    fn revert_to_snapshot(&mut self, log: &mut Log) {
        self.cur = self.snapshot.clone();
        log.trace(format!("VYGIO|REVERT|{:016x}", fnv_io_points(&self.cur)));
    }

    /// `placeGPins`: each pin's GPin (a pin without one is skipped) centred at the chosen positions,
    /// truncated.
    fn place_gpins(&self, gpins: &mut [GPin], which: IoIterate) {
        let at = match which {
            IoIterate::Prev => &self.prev,
            IoIterate::Cur => &self.cur,
            IoIterate::Next => &self.next,
        };
        for (i, p) in self.gpins.iter().enumerate() {
            if let Some(p) = *p {
                gpins[p].cx = at[i].x as i32;
                gpins[p].cy = at[i].y as i32;
            }
        }
    }

    /// `pinLayer`: the layer of the `nth` slot at the coordinate's nearest slot on the edge (a
    /// pin sharing a slot coordinate with an earlier one takes the next layer there, the last if
    /// there is none).
    fn pin_layer(&self, e: io_pins::Edge, pos: f32, nth: usize) -> (String, i32) {
        let slots = &self.edge_slots[edge_ix(e)];
        let slot = slots[io_pins::slot_index_at(slots, pos).round() as usize];
        let first = slots.partition_point(|&s| s < slot);
        let last = slots.partition_point(|&s| s <= slot) - 1;
        self.edge_slot_layers[edge_ix(e)][(first + nth).min(last)].clone()
    }

    /// `halfSize`: the `up:` grid's pin for a box-constrained pin, else its own.
    fn half_size(&self, i: usize) -> (i32, i32) {
        match (&self.boxes[i], &self.top) {
            (Some(_), Some((_, w, h, _))) => (w / 2, h / 2),
            _ => (self.pin_size[i].0 / 2, self.pin_size[i].1 / 2),
        }
    }
}

/// `IoPinBase::IoPinBase`'s pins: every port with a net that is not FIXED, in block order — a
/// port the placer gave no GPin (one on a reset net, say: `dbToNb` is null) among them — with its
/// GPin; and how many of them are already PLACED (GPL-0184).
fn movable_io_ports(ports: &[crate::placer_base::IoPort], port_gpin: &HashMap<String, usize>) -> (Vec<(usize, Option<usize>)>, usize) {
    let mut movable = Vec::new();
    let mut already = 0;
    for (pi, p) in ports.iter().enumerate() {
        if p.fixed || p.net.is_none() {
            continue;
        }
        if p.placed {
            already += 1;
        }
        movable.push((pi, port_gpin.get(&p.name).copied()));
    }
    (movable, already)
}

/// `IoPinBase::seed`, before the projection: a pin already in the database at its box centre;
/// otherwise the centroid of the instance cells on its net (`net_pins`: its GNet's pins, none for a
/// pin with no GPin); with no instance there, the die centre.
fn io_seed(die: crate::placer_base::Rect, bbox: Option<crate::placer_base::Rect>, net_pins: &[usize], gpins: &[GPin], gcells: &[GCell]) -> (f32, f32) {
    if let Some(b) = bbox {
        return (((b.lx + b.ux) / 2) as f32, ((b.ly + b.uy) / 2) as f32);
    }
    let (mut sx, mut sy, mut cnt) = (0i64, 0i64, 0i64);
    for &q in net_pins {
        if let Some(gc) = gpins[q].gcell {
            let g = &gcells[gc];
            if g.is_instance() {
                sx += i64::from((g.lx + g.ux) / 2);
                sy += i64::from((g.ly + g.uy) / 2);
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        (((die.lx + die.ux) / 2) as f32, ((die.ly + die.uy) / 2) as f32)
    } else {
        (sx as f32 / cnt as f32, sy as f32 / cnt as f32)
    }
}

/// `IoPinBase::IoPinBase`: the movable ports (not fixed, on a net; GPL-0184 counts the placed
/// ones) in block order with their pin sizes (an unplaced one a micron square); the `up:` boxes
/// and their grid (GPL-0183); the mirror pairs; the slots; the constraints; each non-follower
/// seeded — its pin's centre, else its net's instance centroid, else the die centre, projected and
/// truncated — then each follower at its master's reflection; the GPins placed there (GPL-0171).
fn init_io_pin_base(log: &mut Log, d: &Design, np: &mut Nesterov) -> Res<IoState> {
    let die = Die { lx: d.die.lx as f32, ly: d.die.ly as f32, ux: d.die.ux as f32, uy: d.die.uy as f32 };
    let (movable, already) = movable_io_ports(&d.ports, &np.port_gpin);
    if already > 0 {
        log.warn("GPL", 184, format!("Concurrent IO placement moves {already} already placed IO pins. Set them FIXED to keep their positions."));
    }
    let n = movable.len();
    let pin_size = movable.iter().map(|&(pi, _)| match d.ports[pi].bbox {
        None => (d.dbu, d.dbu),
        Some(b) => (b.dx().max(1), b.dy().max(1)),
    }).collect();
    let mut io = IoState {
        die,
        names: movable.iter().map(|&(pi, _)| d.ports[pi].name.clone()).collect(),
        gpins: movable.iter().map(|&(_, gp)| gp).collect(),
        pin_size,
        boxes: vec![None; n],
        segs: vec![Vec::new(); n],
        free: Vec::new(),
        follower: vec![None; n],
        is_follower: vec![false; n],
        pairs: Vec::new(),
        edge_slots: Default::default(),
        edge_slot_layers: Default::default(),
        axis_slots: Default::default(),
        ring: Vec::new(),
        ring_begin: [0; 4],
        prev: Vec::new(),
        cur: vec![FloatPoint::default(); n],
        next: Vec::new(),
        snapshot: Vec::new(),
        last: vec![(i32::MIN, i32::MIN); n],
        last_layer: vec![None; n],
        top: None,
        next_calls: 0,
    };
    for (i, &(pi, _)) in movable.iter().enumerate() {
        if let Some(c) = d.ports[pi].own_constraint() {
            if c.0 != c.2 && c.1 != c.3 {
                io.boxes[i] = Some(c);
            }
        }
    }
    if io.boxes.iter().any(Option::is_some) {
        match &d.io.top_grid {
            Some(g) => io.top = Some(g.clone()),
            None => return log.error("GPL", 183, "Concurrent IO placement: IO pins have a top-layer (up:) constraint region but no pin placement grid exists. Call define_pin_shape_pattern first, or drop -place_ios."),
        }
    }
    let index_of: HashMap<&str, usize> = io.names.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    for (i, &(pi, _)) in movable.iter().enumerate() {
        let Some(partner_name) = &d.ports[pi].mirror else { continue };
        let Some(&partner) = index_of.get(partner_name.as_str()) else { continue };
        if io.boxes[i].is_some() || io.boxes[partner].is_some() {
            continue;
        }
        if io.follower[i].is_some() || io.is_follower[i] || io.follower[partner].is_some() || io.is_follower[partner] {
            continue;
        }
        io.follower[i] = Some(partner);
        io.is_follower[partner] = true;
        io.pairs.push((i, partner));
    }
    init_io_slots(d, &mut io);
    init_io_constraints(log, d, &movable, &mut io)?;
    for i in 0..n {
        if io.is_follower[i] {
            continue;
        }
        let net_pins: &[usize] = movable[i].1.map_or(&[], |gp| np.gnets[np.pin_net[gp]].pins.as_slice());
        let (x, y) = io_seed(d.die, d.ports[movable[i].0].bbox, net_pins, &np.gpins, &np.gcells);
        let (px, py) = io.project(i, x, y);
        io.cur[i] = FloatPoint::new((px as i32) as f32, (py as i32) as f32);
    }
    for k in 0..io.pairs.len() {
        let (m, f) = io.pairs[k];
        let p = io.mirror_of(m, io.cur[m]);
        io.cur[f] = FloatPoint::new((p.x as i32) as f32, (p.y as i32) as f32);
    }
    io.prev = io.cur.clone();
    io.next = io.cur.clone();
    io.snapshot = io.cur.clone();
    io.place_gpins(&mut np.gpins, IoIterate::Cur);
    probe_io_init(log, &io);
    log.info("GPL", 171, format!("Concurrent IO placement: {} movable IO pins seeded ({} mirror pairs).", n, io.pairs.len()));
    Ok(io)
}

/// `Replace::initIoPinPlace`: the first region (`getTopLevelNB`), when it is the top level — not
/// when the top level was dropped for having no instances — gets the IO placer, built on the pin
/// placer's slot grid (`buildSlotGrid`, its `VYGIOS` probe).
fn init_io_pin_place(log: &mut Log, d: &Design, np: &mut Nesterov) -> Res<()> {
    if np.nbs.is_empty() {
        return log.error("GPL", 104, "Top-level NesterovBase is not initialized.");
    }
    let top = 0;
    if np.nbs[top].group.is_some() {
        return Ok(());
    }
    match d.io.slots_probe {
        Some((count, h)) => log.trace(format!("VYGIOS|{count}|{h:016x}")),
        None => return refuse(d.io.slots_error.clone().unwrap_or_else(|| "-place_ios: the pin placer's slot grid is not built".into())),
    }
    let io = init_io_pin_base(log, d, np)?;
    np.nbs[top].io = Some(io);
    Ok(())
}

/// `VYGIO|INIT` and one `VYGIOP` line per pin, as the reference's instrument prints them.
fn probe_io_init(log: &mut Log, io: &IoState) {
    let mut hs: u64 = FNV0;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h = (*h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    };
    // the reference's DieEdge numbering: left, right, bottom, top
    for s in &io.free {
        mix(&mut hs, &(edge_ix(s.edge) as i32).to_le_bytes());
        mix(&mut hs, &s.lo.to_le_bytes());
        mix(&mut hs, &s.hi.to_le_bytes());
    }
    let mut he: u64 = FNV0;
    for es in &io.edge_slots {
        mix(&mut he, &(es.len() as u64).to_le_bytes());
        for f in es {
            mix(&mut he, &f.to_le_bytes());
        }
    }
    log.trace(format!("VYGIO|INIT|{}|{}|{}|{:016x}|{:016x}|{}|{:016x}", io.names.len(), io.pairs.len(), io.free.len(), hs, he, io.ring.len(), fnv_io_points(&io.cur)));
    for i in 0..io.names.len() {
        let role = if io.is_master(i) { 1 } else if io.is_follower[i] { 2 } else { 0 };
        log.trace(format!("VYGIOP|{i}|{}|{:08x}|{:08x}|{}|{}|{role}", io.names[i], io.cur[i].x.to_bits(), io.cur[i].y.to_bits(), io.locus(i).len(), i32::from(io.boxes[i].is_some())));
    }
}

/// `initSlots`: the pin placer's slots that are free and on a die edge, per edge sorted by
/// (coordinate along it, layer); the ring (bottom, right, top, left — the top and left runs
/// descending); the axis slots free on both opposite edges.
fn init_io_slots(d: &Design, io: &mut IoState) {
    let width: HashMap<&str, i32> = d.io.pin_layers.0.iter().chain(d.io.pin_layers.1.iter()).map(|(l, w)| (l.as_str(), *w)).collect();
    let mut per_edge: [Vec<(f32, i32, String)>; 4] = Default::default();
    for s in &d.io.slots {
        let Some(e) = s.edge else { continue };
        if s.blocked {
            continue;
        }
        let pos = if e.horizontal() { s.x } else { s.y } as f32;
        per_edge[edge_ix(e)].push((pos, s.level, s.layer.clone()));
    }
    for e in RING_ORDER {
        let k = edge_ix(e);
        per_edge[k].sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite").then(a.1.cmp(&b.1)));
        io.edge_slots[k] = per_edge[k].iter().map(|t| t.0).collect();
        io.edge_slot_layers[k] = per_edge[k].iter().map(|t| (t.2.clone(), width.get(t.2.as_str()).copied().unwrap_or(0))).collect();
        io.ring_begin[k] = io.ring.len();
        let m = io.edge_slots[k].len();
        for j in 0..m {
            io.ring.push((e, io.edge_slots[k][if ring_ascends(e) { j } else { m - 1 - j }]));
        }
    }
    for horizontal in [false, true] {
        let (a, b) = if horizontal { (&io.edge_slots[2], &io.edge_slots[3]) } else { (&io.edge_slots[0], &io.edge_slots[1]) };
        // `std::set_intersection` of two sorted lists, duplicates as many times as both hold them
        let (mut i, mut j, mut out) = (0, 0, Vec::new());
        while i < a.len() && j < b.len() {
            if a[i] < b[j] {
                i += 1;
            } else if b[j] < a[i] {
                j += 1;
            } else {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
        io.axis_slots[usize::from(horizontal)] = out;
    }
}

/// `initConstraints`: the free perimeter — the edges that have slots, less the blocked regions —
/// (GPL-0180 when it is empty and a pin needs it); each edge-constrained pin's interval within it
/// (GPL-0175 when none is left); each mirror pair's master locus narrowed to what reflects onto
/// the follower's, the follower's its reflection (GPL-0178); GPL-0177 when anything constrains.
fn init_io_constraints(log: &mut Log, d: &Design, movable: &[(usize, Option<usize>)], io: &mut IoState) -> Res<()> {
    if movable.is_empty() {
        return Ok(());
    }
    let has_slots = [0, 1, 2, 3].map(|k| !io.edge_slots[k].is_empty());
    io.free = io_pins::free_segments(&io.die, &d.io.blocked, has_slots);
    let any_perimeter = io.boxes.iter().any(Option::is_none);
    if io.free.is_empty() && any_perimeter {
        return log.error("GPL", 180, "Concurrent IO placement: the excluded IO pin regions cover the whole die perimeter, so no perimeter IO pin has a legal position.");
    }
    let mut constrained = 0;
    for (i, &(pi, _)) in movable.iter().enumerate() {
        if io.boxes[i].is_some() {
            continue;
        }
        let Some(cr) = d.ports[pi].own_constraint() else { continue };
        if let Some(seg) = io_pins::rect_to_seg(&io.die, cr) {
            io.segs[i] = io_pins::intersect_segs(&[seg], &io.free);
            if io.segs[i].is_empty() {
                return log.error("GPL", 175, format!("Concurrent IO placement: the constraint region of pin {} is entirely excluded from IO pin placement, so the pin has no legal position.", d.ports[pi].name));
            }
            constrained += 1;
        }
    }
    for k in 0..io.pairs.len() {
        let (m, f) = io.pairs[k];
        let both = io_pins::intersect_segs(io.locus(m), &io_pins::mirror_segs(io.locus(f)));
        if both.is_empty() {
            let (mn, fname) = (&io.names[m], &io.names[f]);
            return log.error("GPL", 178, format!("Concurrent IO placement: mirrored pins {mn} and {fname} cannot both be placed legally - no position on {mn}'s locus reflects onto {fname}'s."));
        }
        io.segs[f] = io_pins::mirror_segs(&both);
        io.segs[m] = both;
    }
    if constrained > 0 || !d.io.blocked.is_empty() {
        log.info("GPL", 177, format!("Concurrent IO placement: {} pins region-constrained, {} free perimeter segments after blocked-region removal.", constrained, io.free.len()));
    }
    Ok(())
}

/// An IO pin to rebuild: `(port, layer, box)`.
pub type IoWrite = (String, String, (i32, i32, i32, i32));

/// `NesterovPlace::updateDb`'s IO half: each region's `updateDbIoPins`.
pub fn io_pin_writes(np: &mut Nesterov, log: &mut Log) -> Vec<IoWrite> {
    let mut out = Vec::new();
    for nb in np.nbs.iter_mut() {
        out.extend(nb_io_pin_writes(nb, log));
    }
    out
}

/// `NesterovBase::updateDbIoPins`: [`IoState::update_db`] for one region (only the top-level one
/// has IO pins).
fn nb_io_pin_writes(nb: &mut Nb, log: &mut Log) -> Vec<IoWrite> {
    nb.io.as_mut().map_or_else(Vec::new, |io| io.update_db(log))
}

impl IoState {
    /// `IoPinBase::updateDb`: each pin at its current position rounded — on the `up:` grid's
    /// layer for a box-constrained pin, else on the layer of its slot (a pin sharing a slot
    /// coordinate on the same edge with an earlier one takes the next layer there) — at its half
    /// size, never under half the layer's width; only the pins whose position or layer changed
    /// since the last write.
    fn update_db(&mut self, log: &mut Log) -> Vec<IoWrite> {
        let mut out = Vec::new();
        let mut pins_at: HashMap<(usize, i32), usize> = HashMap::new();
        for i in 0..self.names.len() {
            let at = self.cur[i];
            let (cx, cy) = (at.x.round() as i32, at.y.round() as i32);
            let (layer, width) = if self.boxes[i].is_some() {
                let (l, _, _, w) = self.top.clone().expect("a box-constrained pin has the grid");
                (l, w)
            } else {
                let e = self.edge_on_locus(i, cx as f32, cy as f32);
                let key = (edge_ix(e), if e.horizontal() { cx } else { cy });
                let nth = *pins_at.get(&key).unwrap_or(&0);
                pins_at.insert(key, nth + 1);
                self.pin_layer(e, if e.horizontal() { at.x } else { at.y }, nth)
            };
            log.trace(format!("VYGIODB|{}|{cx}|{cy}|{layer}", self.names[i]));
            if self.last[i] == (cx, cy) && self.last_layer[i].as_deref() == Some(layer.as_str()) {
                continue;
            }
            let (mut hw, mut hh) = self.half_size(i);
            let min_half = width / 2;
            hw = hw.max(min_half);
            hh = hh.max(min_half);
            out.push((self.names[i].clone(), layer.clone(), (cx - hw, cy - hh, cx + hw, cy + hh)));
            self.last[i] = (cx, cy);
            self.last_layer[i] = Some(layer);
        }
        out
    }
}

/// `GCell::updateLocations` for a cluster: centred on its instances' bounding box (integer
/// centre), as wide and high as their total area at the core's aspect ratio (double, truncated
/// when the box is made).
fn cluster_box(c: &Common, members: &[usize], d: &Design) -> (i32, i32, i32, i32) {
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    let mut area = 0i64;
    for &m in members {
        let i = &c.insts[m];
        area += i64::from(i.dx()) * i64::from(i.dy());
        x0 = x0.min(i.lx);
        y0 = y0.min(i.ly);
        x1 = x1.max(i.ux);
        y1 = y1.max(i.uy);
    }
    let (cx, cy) = ((x0 + x1) / 2, (y0 + y1) / 2);
    let aspect = f64::from(d.core.dx()) / f64::from(d.core.dy());
    let height = (area as f64 / aspect).sqrt();
    let width = height * aspect;
    let (ax, ay) = ((f64::from(cx) - width / 2.0) as i32, (f64::from(cy) - height / 2.0) as i32);
    let (bx, by) = ((f64::from(cx) + width / 2.0) as i32, (f64::from(cy) + height / 2.0) as i32);
    (ax.min(bx), ay.min(by), ax.max(bx), ay.max(by))
}

/// `NesterovBase::getNesterovInstsArea`: standard cells, plus macros scaled by the target density
/// (`round` of a float).
fn nesterov_insts_area(nb: &Nb) -> i64 {
    nb.std_insts_area + (nb.macro_insts_area as f32 * nb.target_density).round() as i64
}

/// `initFillerGCells`: the filler size (the mean instance size between the 5th and 95th
/// percentiles of each dimension), the target density, the filler area and count, and the
/// fillers themselves at `mt19937(0)` positions inside the region.
fn init_filler_gcells(log: &mut Log, d: &Design, c: &Common, base: &Base, nb: &mut Nb, o: &Opts) -> Res<Vec<GCell>> {
    let mut dxs: Vec<i32> = base.place_insts.iter().map(|&k| c.insts[k].dx()).collect();
    let mut dys: Vec<i32> = base.place_insts.iter().map(|&k| c.insts[k].dy()).collect();
    dxs.sort_unstable();
    dys.sort_unstable();
    let n = dxs.len();
    let (mut lo, mut hi) = ((n as f64 * 0.05) as i32, (n as f64 * 0.95) as i32);
    if lo == hi {
        lo = 0;
        hi = n as i32;
    }
    if lo == hi {
        return refuse("a region with no placeable instance (no filler size) is not modelled");
    }
    let (mut sx, mut sy) = (0i64, 0i64);
    for i in lo..hi {
        sx += i64::from(dxs[i as usize]);
        sy += i64::from(dys[i as usize]);
    }
    nb.filler_dx = (sx / i64::from(hi - lo)) as i32;
    nb.filler_dy = (sy / i64::from(hi - lo)) as i32;
    nb.white_space_area = base.region_area - base.non_place_insts_area;
    let tmp_target = (f64::from(nb.std_insts_area as f32 / (nb.white_space_area - nb.macro_insts_area) as f32) + 0.01) as f32;
    nb.target_density = if o.uniform_density { tmp_target } else { o.density };
    let nia = nesterov_insts_area(nb);
    let mut movable = (nb.white_space_area as f32 * nb.target_density) as i64;
    let mut total_filler = movable - nia;
    nb.uniform_target_density = nia as f32 / nb.white_space_area as f32;
    nb.uniform_target_density = (nb.uniform_target_density * 100.0).ceil() / 100.0;
    if total_filler < 0 {
        log.warn(
            "GPL",
            302,
            format!("Target density {:.4} is too low for the available free area.\nAutomatically adjusting to uniform density {:.4}.", nb.target_density, nb.uniform_target_density),
        );
        nb.target_density = nb.uniform_target_density;
        movable = (nb.white_space_area as f32 * nb.target_density) as i64;
        total_filler = movable - nia;
    }
    // Limit the filler count: grow the filler size when there would be too many.
    let scale = (total_filler as f64 / (10.0 * nia as f64)).sqrt();
    if scale > 1.0 {
        let max_x = ((f64::from(d.core.dx()) / 1024.0) as i32).max(nb.filler_dx);
        let max_y = ((f64::from(d.core.dy()) / 1024.0) as i32).max(nb.filler_dy);
        nb.filler_dx = (f64::from(nb.filler_dx) * scale) as i32;
        nb.filler_dy = (f64::from(nb.filler_dy) * scale) as i32;
        nb.filler_dx = nb.filler_dx.min(max_x);
        nb.filler_dy = nb.filler_dy.min(max_y);
    }
    nb.movable_area = movable;
    nb.total_filler_area = total_filler;
    let count = (total_filler / i64::from(nb.filler_dx.wrapping_mul(nb.filler_dy))) as i32;
    let mut rng = Mt19937::new(0);
    let r = base.region_bbox;
    let mut fillers = Vec::with_capacity(count.max(0) as usize);
    for _ in 0..count {
        let (rx, ry) = (rng.next_u32(), rng.next_u32());
        // Unsigned arithmetic, as the reference's `randX % region_dx + region_lx`.
        let cx = ((rx % r.dx() as u32).wrapping_add(r.lx as u32)) as i32;
        let cy = ((ry % r.dy() as u32).wrapping_add(r.ly as u32)) as i32;
        fillers.push(GCell::filler(cx, cy, nb.filler_dx, nb.filler_dy));
    }
    Ok(fillers)
}

/// The constructor's perturbation (`calculatePlacementPerturbationOffset` per placed instance of
/// the region, in its order, with the region's own generator): two draws of a normal with
/// σ = 0.3072 · r, r the given distance (scaled by DBU/1000) or min(half a micron, a row); each
/// rounded; the instance and its pins moved, its cell rebuilt. A distance of exactly 0, or no row
/// height, draws nothing.
#[allow(clippy::too_many_arguments)]
fn perturb_place_insts(d: &Design, c: &mut Common, ip: &mut Ip, base: &Base, inst_cell: &[Option<usize>], gcells: &mut [GCell], o: &Opts, rng: &mut Mt19937) {
    let dist = o.perturb_dist;
    let draws = c.site_y > 0 && dist != 0.0;
    let r = if dist > 0.0 { f64::from(dist) * (f64::from(d.dbu) / 1000.0) } else { (0.5 * f64::from(d.dbu)).min(f64::from(c.site_y)) };
    let sigma = r * 0.3071963263271184;
    for &k in &base.place_insts {
        let (xo, yo) = if draws {
            let dx = normal(rng, 0.0, sigma);
            let dy = normal(rng, 0.0, sigma);
            (dx.round() as i32, dy.round() as i32)
        } else {
            (0, 0)
        };
        let gi = inst_cell[k].expect("a placed instance");
        // A cluster is moved once, from its first instance; the others only drew.
        if gcells[gi].members.first().is_some_and(|&m| m != k) {
            continue;
        }
        let members = if gcells[gi].members.is_empty() { vec![k] } else { gcells[gi].members.clone() };
        // `Instance::setLocation(pb_inst->lx() + x_offset, ...)` for each instance of the cell, then
        // its pins (`Pin::updateLocation`) — `pb_inst->lx()` read anew each time, as the reference
        // reads it (the first instance has already moved when the next is set); a locked instance
        // stays where it is, though its offset was drawn (the stream stays in step).
        for &m in &members {
            if c.insts[m].locked {
                continue;
            }
            let (nx, ny) = (c.insts[k].lx + xo, c.insts[k].ly + yo);
            let i = &mut c.insts[m];
            let (w, h) = (i.dx(), i.dy());
            i.lx = nx;
            i.ly = ny;
            i.ux = i.lx + w;
            i.uy = i.ly + h;
            let (icx, icy) = (i.cx(), i.cy());
            for &p in &ip.inst_pins[m] {
                ip.pins[p].cx = icx + ip.pins[p].off_x;
                ip.pins[p].cy = icy + ip.pins[p].off_y;
            }
        }
        if !gcells[gi].members.is_empty() {
            let (lx, ly, ux, uy) = cluster_box(c, &members, d);
            let cell = &mut gcells[gi];
            cell.lx = lx;
            cell.ly = ly;
            cell.ux = ux;
            cell.uy = uy;
            cell.dlx = lx;
            cell.dly = ly;
            cell.dux = ux;
            cell.duy = uy;
            continue;
        }
        // `GCell::updateLocations` (one instance): the box, density box the same.
        let i = &c.insts[k];
        let cell = &mut gcells[inst_cell[k].expect("a placed instance")];
        cell.lx = i.lx;
        cell.ly = i.ly;
        cell.ux = i.ux;
        cell.uy = i.uy;
        cell.dlx = i.lx;
        cell.dly = i.ly;
        cell.dux = i.ux;
        cell.duy = i.uy;
    }
}

/// `BinGrid::initBins`: the bin count (a power of two per side, scaled by the aspect ratio, so that
/// a bin holds about one average instance at the target density), the bins, their fixed area.
fn init_bins(log: &mut Log, d: &Design, c: &Common, base: &Base, nb: &mut Nb, o: &Opts) {
    let r = base.region_bbox;
    let mut bg = BinGrid { lx: r.lx, ly: r.ly, ux: r.ux, uy: r.uy, ..BinGrid::default() };
    let total_bin_area = i64::from(r.ux - r.lx) * i64::from(r.uy - r.ly);
    let avg = if base.place_insts.is_empty() {
        log.warn("GPL", 306, "GPL component has no placed instances.");
        0
    } else {
        base.place_insts_area / base.place_insts.len() as i64
    };
    let ideal_bin_area = if nb.target_density != 0.0 { (avg as f32 / nb.target_density).round() as i64 } else { 0 };
    let ideal_cnt = if ideal_bin_area != 0 { (total_bin_area / ideal_bin_area) as i32 } else { 0 }.max(4);
    log.info("GPL", 23, format!("Placement target density:   {:10.4}", nb.target_density));
    log.info("GPL", 24, format!("Movable insts average area: {:10.3} um^2", dbu_area(d, avg as f64)));
    log.info("GPL", 25, format!("Ideal bin area:             {:10.3} um^2", dbu_area(d, ideal_bin_area as f64)));
    log.info("GPL", 26, format!("Ideal bin count:            {ideal_cnt:10}"));
    log.info("GPL", 27, format!("Total bin area:             {:10.3} um^2", dbu_area(d, total_bin_area as f64)));
    match o.bin_cnt {
        Some(n) => {
            bg.cnt_x = n;
            bg.cnt_y = n;
        }
        None => {
            let (w, h) = (r.ux - r.lx, r.uy - r.ly);
            let ratio = round_down_to_power_of_two((w.max(h) / w.min(h)) as u32) as i32;
            let mut found = 2;
            while found <= 1024 {
                if (found == 2 || found * (found * ratio) <= ideal_cnt) && 4 * found * (found * ratio) > ideal_cnt {
                    break;
                }
                found *= 2;
            }
            if w > h {
                bg.cnt_x = found * ratio;
                bg.cnt_y = found;
            } else {
                bg.cnt_x = found;
                bg.cnt_y = found * ratio;
            }
        }
    }
    log.info("GPL", 28, format!("{:21} {:7} , {:6}", "Bin count (X, Y):", bg.cnt_x, bg.cnt_y));
    bg.size_x = f64::from(r.ux - r.lx) / f64::from(bg.cnt_x);
    bg.size_y = f64::from(r.uy - r.ly) / f64::from(bg.cnt_y);
    log.info("GPL", 29, format!("{:21} {:7.3} * {:6.3} um", "Bin size (W * H):", bg.size_x / f64::from(d.dbu), bg.size_y / f64::from(d.dbu)));
    bg.bins = Vec::with_capacity((bg.cnt_x * bg.cnt_y) as usize);
    for y in 0..bg.cnt_y {
        for x in 0..bg.cnt_x {
            let b = Bin {
                lx: r.lx + (f64::from(x) * bg.size_x).round() as i32,
                ly: r.ly + (f64::from(y) * bg.size_y).round() as i32,
                ux: r.lx + (f64::from(x + 1) * bg.size_x).round() as i32,
                uy: r.ly + (f64::from(y + 1) * bg.size_y).round() as i32,
                target_density: nb.target_density,
                ..Bin::default()
            };
            if b.ux - b.lx < 0 || b.uy - b.ly < 0 {
                log.warn("GPL", 34, format!("Bin (center: {},{}, index: {}) has negative size: {}, {}", (b.lx + b.ux) / 2, (b.ly + b.uy) / 2, y * bg.cnt_x + x, b.ux - b.lx, b.uy - b.ly));
            }
            bg.bins.push(b);
        }
    }
    log.info("GPL", 30, format!("Number of bins:             {:10}", bg.bins.len()));
    nb.bg = bg;
    // Only initialised once.
    nb.fixed = base.fixed_insts.iter().map(|&k| c.insts[k].clone()).chain(base.dummies.iter().cloned()).collect();
    nb.dbu = d.dbu;
    update_bins_non_place_area(nb);
}

/// The area a union of rectangles covers (coordinate compression; exact).
fn union_area(rects: &[(i32, i32, i32, i32)]) -> i64 {
    let mut xs: Vec<i32> = rects.iter().flat_map(|r| [r.0, r.2]).collect();
    xs.sort_unstable();
    xs.dedup();
    let mut area = 0i64;
    for w in xs.windows(2) {
        let (x0, x1) = (w[0], w[1]);
        let mut spans: Vec<(i32, i32)> = rects.iter().filter(|r| r.0 <= x0 && r.2 >= x1).map(|r| (r.1, r.3)).collect();
        spans.sort_unstable();
        let mut covered = 0i64;
        let mut cur: Option<(i32, i32)> = None;
        for (a, b) in spans {
            match cur {
                Some((ca, cb)) if a <= cb => cur = Some((ca, cb.max(b))),
                Some((ca, cb)) => {
                    covered += i64::from(cb - ca);
                    cur = Some((a, b));
                }
                None => cur = Some((a, b)),
            }
        }
        if let Some((ca, cb)) = cur {
            covered += i64::from(cb - ca);
        }
        area += covered * i64::from(x1 - x0);
    }
    area
}

/// `getOverlapArea`: a fixed instance's area in a bin — exact for a cell; for a macro, a bivariate
/// normal around its centre (σ = a sixth of the half size), never below the plain overlap and
/// never above 1.10 times it.
fn overlap_area(b: &Bin, i: &crate::placer_base::Instance, dbu: i32) -> i64 {
    let (lx, ly, ux, uy) = (b.lx.max(i.lx), b.ly.max(i.ly), b.ux.min(i.ux), b.uy.min(i.uy));
    if lx >= ux || ly >= uy {
        return 0;
    }
    if i.macro_ {
        let f = dbu as f32;
        let mean_x = (i.cx() - i.lx) as f32 / f;
        let mean_y = (i.cy() - i.ly) as f32 / f;
        let cdf = bivariate_normal_cdf(mean_x, mean_y, mean_x / 6.0, mean_y / 6.0, (lx - i.lx) as f32 / f, (ly - i.ly) as f32 / f, (ux - i.lx) as f32 / f, (uy - i.ly) as f32 / f);
        let original = (ux - lx) as f32 * (uy - ly) as f32;
        let scaled = cdf * (i.ux - i.lx) as f32 * (i.uy - i.ly) as f32;
        if scaled >= original {
            return scaled.min((f64::from(original) * 1.10) as f32) as i64;
        }
        return original as i64;
    }
    i64::from(ux - lx) * i64::from(uy - ly)
}

/// `BinGrid::updateBinsNonPlaceArea`: each bin's fixed area — the union of the fixed instances in
/// it (unscaled), and their per-instance areas scaled by the target density, capped at 1.10 times
/// the scaled union.
fn update_bins_non_place_area(nb: &mut Nb) {
    let (fixed, dbu) = (&nb.fixed, nb.dbu);
    let bg = &mut nb.bg;
    for b in bg.bins.iter_mut() {
        b.non_place = 0;
        b.non_place_unscaled = 0;
    }
    let n = bg.bins.len();
    let mut touching: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, i) in fixed.iter().enumerate() {
        if i.lx >= i.ux || i.ly >= i.uy {
            continue;
        }
        let (x0, x1) = bg.idx_x(i.lx, i.ux);
        let (y0, y1) = bg.idx_y(i.ly, i.uy);
        for y in y0..y1 {
            for x in x0..x1 {
                touching[(y * bg.cnt_x + x) as usize].push(k);
            }
        }
    }
    let mut union = vec![0i64; n];
    for (b, t) in touching.iter().enumerate() {
        if t.is_empty() {
            continue;
        }
        let bin = &bg.bins[b];
        let rects: Vec<(i32, i32, i32, i32)> = t
            .iter()
            .map(|&k| (fixed[k].lx.max(bin.lx), fixed[k].ly.max(bin.ly), fixed[k].ux.min(bin.ux), fixed[k].uy.min(bin.uy)))
            .filter(|r| r.0 < r.2 && r.1 < r.3)
            .collect();
        union[b] = union_area(&rects);
        let td = bg.bins[b].target_density;
        bg.bins[b].non_place_unscaled = (union[b] as f32 * td) as i64;
    }
    let mut raw = vec![0i64; n];
    for i in fixed.iter() {
        let (x0, x1) = bg.idx_x(i.lx, i.ux);
        let (y0, y1) = bg.idx_y(i.ly, i.uy);
        for y in y0..y1 {
            for x in x0..x1 {
                let b = (y * bg.cnt_x + x) as usize;
                raw[b] += overlap_area(&bg.bins[b], i, dbu);
            }
        }
    }
    for b in 0..n {
        if raw[b] != 0 {
            let td = bg.bins[b].target_density;
            bg.bins[b].non_place += (raw[b] as f32 * td) as i64;
        }
    }
    for b in 0..n {
        if touching[b].is_empty() {
            continue;
        }
        let cap = (union[b] as f32 * bg.bins[b].target_density * 1.10f32) as i64;
        if bg.bins[b].non_place > cap {
            bg.bins[b].non_place = cap;
        }
    }
}

/// `NesterovBase::updateDensitySize`: a cell of the region narrower than √2 bins is spread to √2
/// bins with its density scaled down to match (the comparison and the size in extended precision).
fn update_density_size(gcells: &mut [GCell], nb: &Nb) {
    let (bsx, bsy) = (nb.bg.size_x, nb.bg.size_y);
    let thr_x = ld::SQRT2.times(Ld::from_f64(bsx));
    let thr_y = ld::SQRT2.times(Ld::from_f64(bsy));
    let size_x = ld::SQRT2.times(Ld::from_f32(bsx as f32)).to_f32();
    let size_y = ld::SQRT2.times(Ld::from_f32(bsy as f32)).to_f32();
    for &gi in &nb.cells {
        let g = &mut gcells[gi];
        let (dx, dy) = (g.dx(), g.dy());
        let (scale_x, dsx) = if Ld::from_u64(dx as u64) < thr_x { (dx as f32 / thr_x.to_f32(), size_x) } else { (1.0, dx as f32) };
        let (scale_y, dsy) = if Ld::from_u64(dy as u64) < thr_y { (dy as f32 / thr_y.to_f32(), size_y) } else { (1.0, dy as f32) };
        g.set_density_size(dsx as i32, dsy as i32);
        g.density_scale = scale_x * scale_y;
    }
}

/// `vygDump("INIT")`: the bin grid, the fillers and every cell as the constructor leaves them.
fn probe_init(log: &mut Log, gcells: &[GCell], nb: &Nb) {
    let (mut hb, mut hd, mut hs, mut hg, mut hn) = (FNV0, FNV0, FNV0, FNV0, FNV0);
    for g in nb.cells.iter().map(|&gi| &gcells[gi]) {
        for v in [g.lx, g.ly, g.ux, g.uy] {
            hb = fnv(&v.to_le_bytes(), hb);
        }
        for v in [g.dlx, g.dly, g.dux, g.duy] {
            hd = fnv(&v.to_le_bytes(), hd);
        }
        hs = fnv(&g.density_scale.to_le_bytes(), hs);
    }
    for b in &nb.bg.bins {
        for v in [b.lx, b.ly, b.ux, b.uy] {
            hg = fnv(&v.to_le_bytes(), hg);
        }
        for v in [b.non_place, b.non_place_unscaled] {
            hn = fnv(&v.to_le_bytes(), hn);
        }
    }
    vyg_dump_count();
    log.trace(format!(
        "VYGNB|INIT|{}|{}|{:016x}|{:016x}|{}|{}|{}|{:08x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}",
        nb.bg.cnt_x,
        nb.bg.cnt_y,
        nb.bg.size_x.to_bits(),
        nb.bg.size_y.to_bits(),
        nb.filler_dx,
        nb.filler_dy,
        nb.fillers,
        nb.target_density.to_bits(),
        hb,
        hd,
        hs,
        hg,
        hn
    ));
}

/// Which slot a gradient update fills.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Slot {
    Prev,
    Cur,
    Next,
}

/// fmt's `{:W.Pe}`: a mantissa with P decimals, `e`, a sign and at least two exponent digits.
fn fmt_e(v: f64, prec: usize, width: usize) -> String {
    let s = format!("{v:.prec$e}");
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    let t = format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    format!("{t:>width$}")
}

/// fmt's `{:g}`: six significant digits, the shorter of fixed and exponent form, no trailing zeros.
/// C's `%.<p>g`: scientific when the exponent of the rounded `%e` form is below -4 or at least
/// `p`, else fixed with `p - 1 - exponent` decimals; trailing zeros dropped either way.
fn fmt_g_prec(v: f64, p: usize) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let p = p.max(1);
    let strip = |s: &str| -> String { if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() } };
    let e_form = format!("{v:.prec$e}", prec = p - 1);
    let (m, e) = e_form.split_once('e').unwrap_or((&e_form, "0"));
    let x: i32 = e.parse().unwrap_or(0);
    if x < -4 || x >= p as i32 {
        format!("{}e{}{:02}", strip(m), if x < 0 { '-' } else { '+' }, x.abs())
    } else {
        let decimals = (p as i32 - 1 - x).max(0) as usize;
        strip(&format!("{v:.decimals$}"))
    }
}

fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let exp = v.abs().log10().floor() as i32;
    let strip = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if !(-4..6).contains(&exp) {
        let s = format!("{v:.5e}");
        let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
        let e: i32 = e.parse().unwrap_or(0);
        format!("{}e{}{:02}", strip(m.to_string()), if e < 0 { '-' } else { '+' }, e.abs())
    } else {
        let decimals = (5 - exp).max(0) as usize;
        strip(format!("{v:.decimals$}"))
    }
}
impl Nesterov {
    /// `GCell::setDensityCenterLocation` with its pins (`GPin::updateDensityLocation`) — region
    /// `b`'s cell `i`.
    fn set_density_center(&mut self, b: usize, i: usize, cx: i32, cy: i32) {
        let gi = self.nbs[b].cells[i];
        let g = &mut self.gcells[gi];
        let (hx, hy) = (g.d_dx() / 2, g.d_dy() / 2);
        g.dlx = cx - hx;
        g.dly = cy - hy;
        g.dux = cx + hx;
        g.duy = cy + hy;
        let (dcx, dcy) = (g.d_cx(), g.d_cy());
        for k in 0..self.gcells[gi].pins.len() {
            let p = self.gcells[gi].pins[k];
            self.gpins[p].cx = dcx + self.gpins[p].off_x;
            self.gpins[p].cy = dcy + self.gpins[p].off_y;
        }
    }

    /// `GCell::setDensityLocation` with its pins.
    fn set_density_location(&mut self, b: usize, i: usize, lx: i32, ly: i32) {
        let gi = self.nbs[b].cells[i];
        let g = &mut self.gcells[gi];
        g.dux = lx + (g.dux - g.dlx);
        g.duy = ly + (g.duy - g.dly);
        g.dlx = lx;
        g.dly = ly;
        let (dcx, dcy) = (g.d_cx(), g.d_cy());
        for k in 0..self.gcells[gi].pins.len() {
            let p = self.gcells[gi].pins[k];
            self.gpins[p].cx = dcx + self.gpins[p].off_x;
            self.gpins[p].cy = dcy + self.gpins[p].off_y;
        }
    }

    /// `updateDensityCoordiLayoutInside`: the density box moved inside the region's grid (float
    /// limits, truncated back to the integer box).
    fn update_density_coordi_layout_inside(&mut self, b: usize, i: usize) {
        let bg = &self.nbs[b].bg;
        let g = &self.gcells[self.nbs[b].cells[i]];
        let mut tlx = (g.dlx as f32).max(bg.lx as f32);
        let mut tly = (g.dly as f32).max(bg.ly as f32);
        if tlx + g.d_dx() as f32 > bg.ux as f32 {
            tlx = (bg.ux - g.d_dx()) as f32;
        }
        if tly + g.d_dy() as f32 > bg.uy as f32 {
            tly = (bg.uy - g.d_dy()) as f32;
        }
        self.set_density_location(b, i, tlx as i32, tly as i32);
    }

    /// `getDensityCoordiLayoutInsideX`.
    fn inside_x(&self, b: usize, i: usize, cx: f32) -> f32 {
        let bg = &self.nbs[b].bg;
        let half = self.gcells[self.nbs[b].cells[i]].d_dx() as f32 / 2.0f32;
        let mut adj = cx;
        if cx - half < bg.lx as f32 {
            adj = bg.lx as f32 + half;
        }
        if cx + half > bg.ux as f32 {
            adj = bg.ux as f32 - half;
        }
        adj
    }

    /// `getDensityCoordiLayoutInsideY`.
    fn inside_y(&self, b: usize, i: usize, cy: f32) -> f32 {
        let bg = &self.nbs[b].bg;
        let half = self.gcells[self.nbs[b].cells[i]].d_dy() as f32 / 2.0f32;
        let mut adj = cy;
        if cy - half < bg.ly as f32 {
            adj = bg.ly as f32 + half;
        }
        if cy + half > bg.uy as f32 {
            adj = bg.uy as f32 - half;
        }
        adj
    }

    /// `BinGrid::updateBinsGCellDensityArea`: each of the region's cells' density box scattered
    /// into its bins (integer accumulators, truncated addends), then per bin, in order, the density
    /// and the overflow — accumulated into an integer through a float, as the reference's `+=` does.
    fn update_bins_gcell_density_area(&mut self, b: usize) {
        let gcells = &self.gcells;
        let Nb { cells, bg, .. } = &mut self.nbs[b];
        for bin in bg.bins.iter_mut() {
            bin.inst_placed_unscaled = 0;
            bin.filler = 0;
        }
        for g in cells.iter().map(|&gi| &gcells[gi]) {
            let (x0, x1) = bg.density_idx_x(g);
            let (y0, y1) = bg.density_idx_y(g);
            if g.is_instance() {
                let macro_ = g.is_macro();
                if !macro_ && !g.is_std() {
                    continue;
                }
                for y in y0..y1 {
                    for x in x0..x1 {
                        let bin = &mut bg.bins[(y * bg.cnt_x + x) as usize];
                        let mut a = overlap_density_area(bin, g) * g.density_scale;
                        if macro_ {
                            a *= bin.target_density;
                        }
                        bin.inst_placed_unscaled += a as i64;
                    }
                }
            } else if g.is_filler() {
                for y in y0..y1 {
                    for x in x0..x1 {
                        let bin = &mut bg.bins[(y * bg.cnt_x + x) as usize];
                        bin.filler += (overlap_density_area(bin, g) * g.density_scale) as i64;
                    }
                }
            }
        }
        bg.overflow = 0;
        bg.overflow_unscaled = 0;
        for bin in bg.bins.iter_mut() {
            bin.inst_placed = bin.inst_placed_unscaled;
            let scaled = bin.area() as f32 * bin.target_density;
            bin.density = (bin.inst_placed as f32 + bin.filler as f32 + bin.non_place as f32) / scaled;
            let o = 0.0f32.max(bin.inst_placed as f32 + bin.non_place as f32 - scaled);
            bg.overflow = (bg.overflow as f32 + o) as i64;
            let ou = 0.0f32.max(bin.inst_placed_unscaled as f32 + bin.non_place_unscaled as f32 - scaled);
            bg.overflow_unscaled = (bg.overflow_unscaled as f32 + ou) as i64;
        }
    }

    /// `updateGCellDensityCenterLocation`: every cell's density centre (truncated); the IO pins
    /// at the matching positions (`placeGPins`: the previous ones for the previous look-ahead
    /// point, the next for the next, else the current); then the bins.
    fn update_gcell_density_center_location(&mut self, b: usize, coords: &[FloatPoint], which: IoIterate) {
        for (i, c) in coords.iter().enumerate() {
            self.set_density_center(b, i, c.x as i32, c.y as i32);
        }
        if let Some(io) = self.nbs[b].io.as_ref() {
            io.place_gpins(&mut self.gpins, which);
        }
        self.update_bins_gcell_density_area(b);
    }

    /// `updateDensityFieldBin`: the bins' densities through the solver, back as potential and field.
    fn update_density_field_bin(&mut self, b: usize) {
        let Nb { bg, fft, .. } = &mut self.nbs[b];
        let ny = bg.cnt_y as usize;
        let cnt_x = bg.cnt_x as usize;
        for (k, bin) in bg.bins.iter().enumerate() {
            let (x, y) = (k % cnt_x, k / cnt_x);
            fft.density[x * ny + y] = bin.density;
        }
        fft.solve();
        for (k, bin) in bg.bins.iter_mut().enumerate() {
            let (x, y) = (k % cnt_x, k / cnt_x);
            bin.field_x = fft.field_x[x * ny + y];
            bin.field_y = fft.field_y[x * ny + y];
            bin.phi = fft.phi[x * ny + y];
        }
    }

    /// `NesterovBaseCommon::getHpwl`: every net's box from its pins, summed.
    fn hpwl(&mut self) -> i64 {
        let mut total = 0i64;
        for n in 0..self.gnets.len() {
            self.update_box(n);
            total += self.gnets[n].hpwl();
        }
        total
    }

    /// `GNet::updateBox`.
    fn update_box(&mut self, n: usize) {
        let (mut lx, mut ly, mut ux, mut uy) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for &p in &self.gnets[n].pins {
            let q = &self.gpins[p];
            lx = lx.min(q.cx);
            ly = ly.min(q.cy);
            ux = ux.max(q.cx);
            uy = uy.max(q.cy);
        }
        let g = &mut self.gnets[n];
        g.lx = lx;
        g.ly = ly;
        g.ux = ux;
        g.uy = uy;
    }

    /// `updateWireLengthForceWA`: per net, per pin in the net's order, the shifted exponentials of
    /// the WA model (`fastExp`) where above the force bar, accumulated into the net.
    fn update_wirelength_force_wa(&mut self) {
        let (cx, cy) = (self.wl_coef_x, self.wl_coef_y);
        for p in self.gpins.iter_mut() {
            p.has_min_x = false;
            p.has_max_x = false;
            p.has_min_y = false;
            p.has_max_y = false;
            p.min_x = 0.0;
            p.max_x = 0.0;
            p.min_y = 0.0;
            p.max_y = 0.0;
        }
        for n in 0..self.gnets.len() {
            {
                let g = &mut self.gnets[n];
                g.min_x = 0.0;
                g.x_min_x = 0.0;
                g.max_x = 0.0;
                g.x_max_x = 0.0;
                g.min_y = 0.0;
                g.y_min_y = 0.0;
                g.max_y = 0.0;
                g.y_max_y = 0.0;
            }
            self.update_box(n);
            let (nlx, nly, nux, nuy) = (self.gnets[n].lx, self.gnets[n].ly, self.gnets[n].ux, self.gnets[n].uy);
            for k in 0..self.gnets[n].pins.len() {
                let pi = self.gnets[n].pins[k];
                let (px, py) = (self.gpins[pi].cx, self.gpins[pi].cy);
                let emin_x = (nlx - px) as f32 * cx;
                let emax_x = (px - nux) as f32 * cx;
                let emin_y = (nly - py) as f32 * cy;
                let emax_y = (py - nuy) as f32 * cy;
                if emin_x > MIN_WIRELENGTH_FORCE_BAR {
                    let v = fast_exp(emin_x);
                    self.gpins[pi].has_min_x = true;
                    self.gpins[pi].min_x = v;
                    self.gnets[n].min_x += v;
                    self.gnets[n].x_min_x += px as f32 * v;
                }
                if emax_x > MIN_WIRELENGTH_FORCE_BAR {
                    let v = fast_exp(emax_x);
                    self.gpins[pi].has_max_x = true;
                    self.gpins[pi].max_x = v;
                    self.gnets[n].max_x += v;
                    self.gnets[n].x_max_x += px as f32 * v;
                }
                if emin_y > MIN_WIRELENGTH_FORCE_BAR {
                    let v = fast_exp(emin_y);
                    self.gpins[pi].has_min_y = true;
                    self.gpins[pi].min_y = v;
                    self.gnets[n].min_y += v;
                    self.gnets[n].y_min_y += py as f32 * v;
                }
                if emax_y > MIN_WIRELENGTH_FORCE_BAR {
                    let v = fast_exp(emax_y);
                    self.gpins[pi].has_max_y = true;
                    self.gpins[pi].max_y = v;
                    self.gnets[n].max_y += v;
                    self.gnets[n].y_max_y += py as f32 * v;
                }
            }
        }
    }

    /// `getWireLengthGradientPinWA` (JingWei's thesis eq. 4.13): the `1.0 ± coef · x` terms and
    /// the whole quotient in double, the result a float.
    fn wl_gradient_pin(&self, p: usize, net: usize) -> FloatPoint {
        let q = &self.gpins[p];
        let g = &self.gnets[net];
        let (cx, cy) = (self.wl_coef_x, self.wl_coef_y);
        let (mut gmin_x, mut gmax_x, mut gmin_y, mut gmax_y) = (0f32, 0f32, 0f32, 0f32);
        if q.has_min_x {
            let num = f64::from(g.min_x) * (f64::from(q.min_x) * (1.0 - f64::from(cx * q.cx as f32))) + f64::from(cx * q.min_x * g.x_min_x);
            gmin_x = (num / f64::from(g.min_x * g.min_x)) as f32;
        }
        if q.has_max_x {
            let num = f64::from(g.max_x) * (f64::from(q.max_x) * (1.0 + f64::from(cx * q.cx as f32))) - f64::from(cx * q.max_x * g.x_max_x);
            gmax_x = (num / f64::from(g.max_x * g.max_x)) as f32;
        }
        if q.has_min_y {
            let num = f64::from(g.min_y) * (f64::from(q.min_y) * (1.0 - f64::from(cy * q.cy as f32))) + f64::from(cy * q.min_y * g.y_min_y);
            gmin_y = (num / f64::from(g.min_y * g.min_y)) as f32;
        }
        if q.has_max_y {
            let num = f64::from(g.max_y) * (f64::from(q.max_y) * (1.0 + f64::from(cy * q.cy as f32))) - f64::from(cy * q.max_y * g.y_max_y);
            gmax_y = (num / f64::from(g.max_y * g.max_y)) as f32;
        }
        FloatPoint::new(gmin_x - gmax_x, gmin_y - gmax_y)
    }

    /// `getWireLengthGradientWA`: the cell's pins in order, each weighted by its net (`gi`: the
    /// cell in the common store).
    /// The wirelength half of a cell's Jacobi preconditioner (`refreshWireLengthPreconditioners`,
    /// OpenROAD #12427, in the b6cfa691 pin): the sum, in pin order from 0, of each pin's net
    /// total weight — a filler, with no pins, 0. Upstream caches it and refreshes the cache at
    /// every point the weights change (construction, `fixPointers`, after the timing-driven
    /// weights, after the routability weights, after the power weights), so summing it here is
    /// the same value. (Before: the pin count, which it equals while every weight is 1.)
    fn wire_length_preconditioner(&self, gi: usize) -> f32 {
        wl_preconditioner(&self.gcells[gi].pins, &self.gnets, &self.pin_net)
    }

    fn wl_gradient(&self, gi: usize, pin_net: &[usize]) -> FloatPoint {
        let mut s = FloatPoint::default();
        for &p in &self.gcells[gi].pins {
            let n = pin_net[p];
            let mut t = self.wl_gradient_pin(p, n);
            let w = self.gnets[n].total_weight();
            t.x *= w;
            t.y *= w;
            s.x += t.x;
            s.y += t.y;
        }
        s
    }

    /// `getDensityGradient`: the field over the region's bins the density box covers (x outer,
    /// y inner), weighted by the scaled overlap.
    fn density_gradient(&self, b: usize, i: usize) -> FloatPoint {
        let bg = &self.nbs[b].bg;
        let g = &self.gcells[self.nbs[b].cells[i]];
        let (x0, x1) = bg.density_idx_x(g);
        let (y0, y1) = bg.density_idx_y(g);
        let mut f = FloatPoint::default();
        for x in x0..x1 {
            for y in y0..y1 {
                let bin = &bg.bins[(y * bg.cnt_x + x) as usize];
                let a = overlap_density_area(bin, g) * g.density_scale;
                f.x += a * bin.field_x;
                f.y += a * bin.field_y;
            }
        }
        f
    }
}

impl Nesterov {
    /// `NesterovBase::updateGradients` into one slot: every cell's WA and density gradient, the
    /// preconditioned sum, then (serially, in cell order) the two absolute sums.
    fn update_gradients(&mut self, b: usize, slot: Slot) {
        if self.nbs[b].is_converged {
            return;
        }
        let n = self.nbs[b].cells.len();
        let mut wl = vec![FloatPoint::default(); n];
        let mut den = vec![FloatPoint::default(); n];
        let mut sum = vec![FloatPoint::default(); n];
        for i in 0..n {
            wl[i] = self.wl_gradient(self.nbs[b].cells[i], &self.pin_net);
        }
        for i in 0..n {
            den[i] = self.density_gradient(b, i);
        }
        let p = self.nbs[b].density_penalty;
        for i in 0..n {
            let g = &self.gcells[self.nbs[b].cells[i]];
            sum[i].x = wl[i].x + p * den[i].x;
            sum[i].y = wl[i].y + p * den[i].y;
            let wl_pre = self.wire_length_preconditioner(self.nbs[b].cells[i]);
            let area = g.dx() as f32 * g.dy() as f32;
            let pre_x = (wl_pre + p * area).max(MIN_PRECONDITIONER);
            let pre_y = (wl_pre + p * area).max(MIN_PRECONDITIONER);
            sum[i].x /= pre_x;
            sum[i].y /= pre_y;
        }
        let nb = &mut self.nbs[b];
        nb.wl_grad_sum = 0.0;
        nb.density_grad_sum = 0.0;
        for i in 0..n {
            nb.wl_grad_sum += wl[i].x.abs();
            nb.wl_grad_sum += wl[i].y.abs();
            nb.density_grad_sum += den[i].x.abs();
            nb.density_grad_sum += den[i].y.abs();
        }
        match slot {
            Slot::Prev => {
                nb.prev_slp_wl = wl;
                nb.prev_slp_den = den;
                nb.prev_slp_sum = sum;
            }
            Slot::Cur => {
                nb.cur_slp_wl = wl;
                nb.cur_slp_den = den;
                nb.cur_slp_sum = sum;
            }
            Slot::Next => {
                nb.next_slp_wl = wl;
                nb.next_slp_den = den;
                nb.next_slp_sum = sum;
            }
        }
    }

    /// `NesterovPlace::npUpdate*Gradient(nb)`: a zero WA sum halves the coefficients and retries
    /// (up to ten times, a count shared by every region); a NaN or infinite sum is a divergence
    /// (`checkInvalidValues`, GPL-0306).
    fn np_update_gradient(&mut self, b: usize, slot: Slot) {
        self.update_gradients(b, slot);
        if self.nbs[b].wl_grad_sum == 0.0 && self.recursion_wl < MAX_RECURSION_WL_COEF {
            self.wl_coef_x = (f64::from(self.wl_coef_x) * 0.5) as f32;
            self.wl_coef_y = (f64::from(self.wl_coef_y) * 0.5) as f32;
            self.base_wl_coef = (f64::from(self.base_wl_coef) * 0.5) as f32;
            self.update_wirelength_force_wa();
            self.recursion_wl += 1;
            self.np_update_gradient(b, slot);
            return;
        }
        let bad = |v: f32| v.is_nan() || v.is_infinite();
        if bad(self.nbs[b].wl_grad_sum) || bad(self.nbs[b].density_grad_sum) {
            self.diverge = Some((306, "RePlAce diverged at wire/density gradient Sum. An internal value is NaN or Inf."));
            self.num_region_diverged = 1;
        }
    }

    /// `NesterovPlace::updateWireLengthCoef`: from the overflow (double arithmetic, `pow`), times
    /// the base coefficient.
    fn update_wirelength_coef(&mut self, overflow: f32) {
        let c = if overflow > 1.0 {
            0.1f64 as f32
        } else if f64::from(overflow) < 0.1 {
            10.0
        } else {
            (1.0 / 10f64.powf((f64::from(overflow) - 0.1) * 20.0 / 9.0 - 1.0)) as f32
        };
        self.wl_coef_x = c * self.base_wl_coef;
        self.wl_coef_y = c * self.base_wl_coef;
    }

    /// `NesterovBase::spreadStackedGCells` (OpenROAD #12408 + #12411, in the b6cfa691 pin), run
    /// for each region before its `initDensity1`: cells that would feel identical forces are
    /// pulled apart.
    /// - Each movable, unlocked instance cell is first moved inside the grid
    ///   (`updateDensityCoordiLayoutInside`), then keyed by its density centre, its density size
    ///   and its pins as (net, offset x, offset y), sorted — a net of one pin left out. Only the
    ///   key's equality matters: each stack is placed on its own.
    /// - A stack of n ≥ 2 goes on a near-square grid: ceil(√n) columns, ⌈n / columns⌉ rows; the
    ///   pitch is the cell's density size, cut to the region size over the columns (rows), at
    ///   least 1. The grid is centred on the stack, then clamped into the region (from its low
    ///   edge when it cannot fit). Cell i (in the region's cell order) goes to the centre of slot
    ///   (i mod columns, i div columns) and is moved inside the grid again.
    /// - GPL-0132 counts the cells of every stack spread.
    fn spread_stacked_gcells(&mut self, log: &mut Log, b: usize) {
        let mut pin_net = vec![usize::MAX; self.gpins.len()];
        for (ni, net) in self.gnets.iter().enumerate() {
            for &p in &net.pins {
                pin_net[p] = ni;
            }
        }
        type Key = (i32, i32, i32, i32, Vec<(usize, i32, i32)>);
        let mut stacks: std::collections::BTreeMap<Key, Vec<usize>> = std::collections::BTreeMap::new();
        for i in 0..self.nbs[b].cells.len() {
            let gi = self.nbs[b].cells[i];
            if !(self.gcells[gi].is_instance() && !self.gcells[gi].locked) {
                continue;
            }
            self.update_density_coordi_layout_inside(b, i);
            let g = &self.gcells[gi];
            let pins = stack_pins(g.pins.iter().filter(|&&p| pin_net[p] != usize::MAX).map(|&p| (pin_net[p], self.gnets[pin_net[p]].pins.len(), self.gpins[p].off_x, self.gpins[p].off_y)));
            stacks.entry((g.d_cx(), g.d_cy(), g.d_dx(), g.d_dy(), pins)).or_default().push(i);
        }
        let mut spread_count = 0usize;
        let bg = (self.nbs[b].bg.lx, self.nbs[b].bg.ly, self.nbs[b].bg.ux, self.nbs[b].bg.uy);
        for (key, cells) in &stacks {
            if cells.len() < 2 {
                continue;
            }
            spread_count += cells.len();
            let slots = stack_slots(cells.len(), (key.0, key.1), (key.2, key.3), bg);
            for (&i, &(x, y)) in cells.iter().zip(&slots) {
                self.set_density_center(b, i, x, y);
                self.update_density_coordi_layout_inside(b, i);
            }
        }
        if spread_count > 0 {
            log.info("GPL", 132, format!("Spread {spread_count} movable instances that started at the same location as another."));
        }
    }

    /// `initDensity1`: every cell inside the grid, the four coordinate slots at its density
    /// centre, the bins, the first HPWL, the field, the base WA coefficient and the overflow.
    fn init_density1(&mut self, b: usize) {
        let n = self.nbs[b].cells.len();
        {
            let nb = &mut self.nbs[b];
            for v in [&mut nb.cur_slp, &mut nb.next_slp, &mut nb.prev_slp, &mut nb.cur, &mut nb.next] {
                v.resize(n, FloatPoint::default());
            }
            for v in [&mut nb.cur_slp_wl, &mut nb.cur_slp_den, &mut nb.cur_slp_sum, &mut nb.next_slp_wl, &mut nb.next_slp_den, &mut nb.next_slp_sum, &mut nb.prev_slp_wl, &mut nb.prev_slp_den, &mut nb.prev_slp_sum] {
                v.resize(n, FloatPoint::default());
            }
            for v in [&mut nb.snapshot, &mut nb.snapshot_slp, &mut nb.snapshot_slp_sum, &mut nb.snapshot_prev_slp_sum] {
                v.resize(n, FloatPoint::default());
            }
        }
        for i in 0..n {
            self.update_density_coordi_layout_inside(b, i);
            let g = &self.gcells[self.nbs[b].cells[i]];
            let p = FloatPoint::new(g.d_cx() as f32, g.d_cy() as f32);
            let nb = &mut self.nbs[b];
            nb.cur_slp[i] = p;
            nb.prev_slp[i] = p;
            nb.cur[i] = p;
        }
        let cs = self.nbs[b].cur_slp.clone();
        self.update_gcell_density_center_location(b, &cs, IoIterate::Cur);
        let hpwl = self.hpwl();
        self.nbs[b].prev_hpwl = hpwl;
        self.update_density_field_bin(b);
        let init_wl = self.o.init_wirelength_coef;
        let nb = &mut self.nbs[b];
        nb.base_wl_coef_nb = (f64::from(init_wl) / (f64::from((nb.bg.size_x + nb.bg.size_y) as f32) * 0.5)) as f32;
        let nia = nesterov_insts_area(nb) as f32;
        nb.sum_overflow = nb.bg.overflow as f32 / nia;
        nb.sum_overflow_unscaled = nb.bg.overflow_unscaled as f32 / nia;
    }

    /// `updateInitialPrevSLPCoordi`: a step back along the current gradient, kept inside.
    fn update_initial_prev_slp_coordi(&mut self, b: usize) {
        let c = self.initial_prev_coordi_update_coef;
        for i in 0..self.nbs[b].cells.len() {
            // a locked cell's previous point is its current one
            if self.gcells[self.nbs[b].cells[i]].locked {
                self.nbs[b].prev_slp[i] = self.nbs[b].cur_slp[i];
                continue;
            }
            let px = self.nbs[b].cur_slp[i].x - c * self.nbs[b].cur_slp_sum[i].x;
            let py = self.nbs[b].cur_slp[i].y - c * self.nbs[b].cur_slp_sum[i].y;
            self.nbs[b].prev_slp[i] = FloatPoint::new(self.inside_x(b, i, px), self.inside_y(b, i, py));
        }
    }

    /// `initDensity2`: the first penalty (WA sum over density sum, times the initial factor), the
    /// overflow, and the first step length (`getStepLength`: coordinate distance over gradient
    /// distance).
    fn init_density2(&mut self, b: usize) -> f32 {
        if self.nbs[b].wl_grad_sum == 0.0 {
            self.nbs[b].density_penalty = self.o.init_density_penalty;
            self.update_gradients(b, Slot::Prev);
        }
        let idp = self.o.init_density_penalty;
        let nb = &mut self.nbs[b];
        if nb.wl_grad_sum != 0.0 {
            nb.density_penalty = (nb.wl_grad_sum / nb.density_grad_sum) * idp;
        }
        let nia = nesterov_insts_area(nb) as f32;
        nb.sum_overflow = nb.bg.overflow as f32 / nia;
        nb.sum_overflow_unscaled = nb.bg.overflow_unscaled as f32 / nia;
        nb.coordi_distance = distance(&nb.prev_slp, &nb.cur_slp);
        let grad = distance(&nb.prev_slp_sum, &nb.cur_slp_sum);
        nb.step_length = nb.coordi_distance / grad;
        nb.step_length
    }

    /// A state probe (`vygDump`) of region `b`, in the instrumented reference's format.
    fn probe(&self, log: &mut Log, b: usize, tag: &str, iter: i32, a: f32, bb: f32) {
        let nb = &self.nbs[b];
        // VYG_NP_CELLS_AT=<n>: at the n-th probe (INIT is the first), every cell's boxes and vectors
        let n = vyg_dump_count();
        if std::env::var("VYG_NP_CELLS_AT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(n) {
            for (i, g) in nb.cells.iter().map(|&gi| &self.gcells[gi]).enumerate() {
                let v = [nb.prev_slp[i].x, nb.prev_slp[i].y, nb.cur_slp[i].x, nb.cur_slp[i].y, nb.cur_slp_wl[i].x, nb.cur_slp_wl[i].y, nb.cur_slp_den[i].x, nb.cur_slp_den[i].y];
                let hex: Vec<String> = v.iter().map(|f| format!("{:08x}", f.to_bits())).collect();
                eprintln!("VYGNBA|{i}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}", g.lx, g.ly, g.ux, g.uy, g.dlx, g.dly, g.dux, g.duy, g.pins.len(), hex.join("|"));
            }
        }
        if tag == "NPINIT" && std::env::var_os("VYG_NP_CELLS").is_some() {
            for (i, g) in nb.cells.iter().map(|&gi| &self.gcells[gi]).enumerate() {
                let v = [nb.cur_slp_wl[i].x, nb.cur_slp_wl[i].y, nb.cur_slp_den[i].x, nb.cur_slp_den[i].y, nb.cur_slp_sum[i].x, nb.cur_slp_sum[i].y, nb.prev_slp_wl[i].x, nb.prev_slp_wl[i].y, nb.prev_slp_sum[i].x, nb.prev_slp_sum[i].y];
                let hex: Vec<String> = v.iter().map(|f| format!("{:08x}", f.to_bits())).collect();
                eprintln!("VYGNBC|{i}|{}|{}|{}|{}", g.pins.len(), g.dx(), g.dy(), hex.join("|"));
            }
        }
        let (mut hd, mut hf, mut hp) = (FNV0, FNV0, FNV0);
        for bin in &nb.bg.bins {
            hd = fnv(&bin.density.to_le_bytes(), hd);
            hf = fnv(&bin.field_x.to_le_bytes(), hf);
            hf = fnv(&bin.field_y.to_le_bytes(), hf);
            hp = fnv(&bin.phi.to_le_bytes(), hp);
        }
        log.trace(format!(
            "VYGNB|{tag}|{iter}|{:08x}|{:08x}|{:08x}|{:08x}|{:08x}|{:08x}|{:08x}|{:08x}|{}|{}|{}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}|{:016x}",
            a.to_bits(),
            bb.to_bits(),
            nb.step_length.to_bits(),
            nb.density_penalty.to_bits(),
            nb.sum_overflow.to_bits(),
            nb.sum_overflow_unscaled.to_bits(),
            nb.wl_grad_sum.to_bits(),
            nb.density_grad_sum.to_bits(),
            nb.prev_hpwl,
            nb.bg.overflow,
            nb.bg.overflow_unscaled,
            fnv_points(&nb.cur_slp),
            fnv_points(&nb.cur),
            fnv_points(&nb.prev_slp),
            fnv_points(&nb.cur_slp_sum),
            fnv_points(&nb.prev_slp_sum),
            hd,
            hf,
            hp
        ));
    }

    /// `NesterovPlace::init`: every region's density init, the WA coefficient from their mean
    /// overflow and mean base coefficient, per region the current gradient, an approximate
    /// previous point, its bins and field; the WA forces there; per region the previous gradient;
    /// then each region's first step length — a NaN or infinite one re-runs the whole init with a
    /// ten times larger back-step (and the loop stops: the outer init finishes after the inner).
    fn np_init(&mut self, log: &mut Log) -> Res<()> {
        let mut total_sum_overflow = 0.0f32;
        let mut total_base_wl_coef = 0.0f32;
        for b in 0..self.nbs.len() {
            self.spread_stacked_gcells(log, b);
            self.init_density1(b);
            total_sum_overflow += self.nbs[b].sum_overflow;
            total_base_wl_coef += self.nbs[b].base_wl_coef_nb;
        }
        let n = self.nbs.len() as f32;
        self.average_overflow = total_sum_overflow / n;
        self.base_wl_coef = total_base_wl_coef / n;
        self.update_wirelength_coef(self.average_overflow);
        self.update_wirelength_force_wa();
        for b in 0..self.nbs.len() {
            self.np_update_gradient(b, Slot::Cur);
            self.update_initial_prev_slp_coordi(b);
            let p = self.nbs[b].prev_slp.clone();
            self.update_gcell_density_center_location(b, &p, IoIterate::Prev);
            self.update_density_field_bin(b);
        }
        self.update_wirelength_force_wa();
        for b in 0..self.nbs.len() {
            self.np_update_gradient(b, Slot::Prev);
        }
        for b in 0..self.nbs.len() {
            let step = self.init_density2(b);
            if (step.is_nan() || step.is_infinite()) && self.recursion_init_slp < MAX_RECURSION_INIT_SLP_COEF {
                self.initial_prev_coordi_update_coef *= 10.0;
                self.recursion_init_slp += 1;
                self.np_init(log)?;
                break;
            }
            if step.is_nan() || step.is_infinite() {
                return log.error("GPL", 304, format!("RePlAce diverged at initial iteration with steplength being {step}. Re-run with a smaller init_density_penalty value."));
            }
        }
        for b in 0..self.nbs.len() {
            self.probe(log, b, "NPINIT", -1, self.wl_coef_x, self.base_wl_coef);
        }
        Ok(())
    }

    /// `nesterovUpdateCoordinates`: the next point and the next look-ahead point, kept inside; the
    /// bins and the field at the look-ahead point.
    fn nesterov_update_coordinates(&mut self, log: &mut Log, b: usize, coeff: f32) {
        if self.nbs[b].is_converged {
            return;
        }
        let s = self.nbs[b].step_length;
        for k in 0..self.nbs[b].cells.len() {
            // a locked cell stays where it is
            if self.gcells[self.nbs[b].cells[k]].locked {
                let nb = &mut self.nbs[b];
                nb.next[k] = nb.cur[k];
                nb.next_slp[k] = nb.cur_slp[k];
                continue;
            }
            let nb = &self.nbs[b];
            let nx = nb.cur_slp[k].x + s * nb.cur_slp_sum[k].x;
            let ny = nb.cur_slp[k].y + s * nb.cur_slp_sum[k].y;
            let sx = nx + coeff * (nx - nb.cur[k].x);
            let sy = ny + coeff * (ny - nb.cur[k].y);
            self.nbs[b].next[k] = FloatPoint::new(self.inside_x(b, k, nx), self.inside_y(b, k, ny));
            self.nbs[b].next_slp[k] = FloatPoint::new(self.inside_x(b, k, sx), self.inside_y(b, k, sy));
        }
        if let Some(mut io) = self.nbs[b].io.take() {
            io.compute_next(log, &self.gnets, &self.gpins, &self.pin_net);
            self.nbs[b].io = Some(io);
        }
        let ns = self.nbs[b].next_slp.clone();
        self.update_gcell_density_center_location(b, &ns, IoIterate::Next);
        self.update_density_field_bin(b);
    }

    /// `nesterovUpdateStepLength`: see [`step_length_rule`].
    fn nesterov_update_step_length(&mut self, b: usize) -> bool {
        let nb = &mut self.nbs[b];
        if nb.is_converged {
            return true;
        }
        nb.coordi_distance = distance(&nb.cur_slp, &nb.next_slp);
        let grad = distance(&nb.cur_slp_sum, &nb.next_slp_sum);
        let (step, accepted, diverged) = step_length_rule(nb.step_length, nb.coordi_distance, grad);
        nb.step_length = step;
        nb.is_diverged |= diverged;
        accepted
    }

    /// `NesterovPlace::doBackTracking`: up to ten trial steps, every region each time, until every
    /// region's step length settles.
    fn do_back_tracking(&mut self, log: &mut Log, coeff: f32) {
        for nbt in 0..MAX_BACK_TRACK {
            for b in 0..self.nbs.len() {
                self.nesterov_update_coordinates(log, b, coeff);
            }
            self.update_wirelength_force_wa();
            self.num_region_diverged = 0;
            for b in 0..self.nbs.len() {
                self.np_update_gradient(b, Slot::Next);
                self.num_region_diverged += i32::from(self.nbs[b].is_diverged);
            }
            if self.num_region_diverged > 0 {
                self.diverge = Some((306, "RePlAce diverged at wire/density gradient Sum."));
                break;
            }
            let mut ok = 0usize;
            self.num_region_diverged = 0;
            for b in 0..self.nbs.len() {
                ok += usize::from(self.nesterov_update_step_length(b));
                self.num_region_diverged += i32::from(self.nbs[b].is_diverged);
            }
            if self.num_region_diverged > 0 {
                self.diverge = Some((305, "RePlAce diverged during gradient descent calculation, resulting in an invalid step length (Inf or NaN). This is often caused by numerical instability or high placement density. Consider reducing placement density to potentially resolve the issue."));
                break;
            }
            for b in 0..self.nbs.len() {
                self.probe(log, b, "BT", nbt, self.wl_coef_x, coeff);
            }
            if ok != self.nbs.len() {
                break;
            }
        }
    }

    /// `nesterovAdjustPhi`: the maximum phi coefficient drops 1% once overflow is below 0.35, and
    /// never to 1.0 or below.
    fn nesterov_adjust_phi(&mut self, b: usize) {
        let nb = &mut self.nbs[b];
        if nb.is_converged {
            return;
        }
        if !nb.max_phi_coef_changed && nb.sum_overflow_unscaled < 0.35f32 {
            nb.max_phi_coef_changed = true;
            nb.max_phi_coef = (f64::from(nb.max_phi_coef) * 0.99) as f32;
        }
        if nb.max_phi_coef <= 1.0f32 {
            nb.max_phi_coef = 1.01f32;
        }
    }

    /// `getPhiCoef`: `max · max^(-Δ)` in double for a growing HPWL, `max` otherwise; at least `min`.
    fn phi_coef(&self, b: usize, scaled_diff_hpwl: f32) -> f32 {
        let m = self.nbs[b].max_phi_coef;
        let r = if scaled_diff_hpwl < 0.0 { f64::from(m) } else { f64::from(m) * f64::from(m).powf(-f64::from(scaled_diff_hpwl)) } as f32;
        self.o.min_phi_coef.max(r)
    }

    /// `NesterovBase::updateNextIter`: rotate the slots, the overflow over a floor that grows with
    /// the iteration, the progress row every tenth iteration (the header only from the top level;
    /// a region's row names it), the penalty times the phi coefficient, and the divergence
    /// watermark.
    fn nb_update_next_iter(&mut self, log: &mut Log, d: &Design, b: usize, iter: i32) {
        if self.nbs[b].is_converged {
            return;
        }
        let max_iter = self.max_iter;
        {
            let nb = &mut self.nbs[b];
            std::mem::swap(&mut nb.prev_slp, &mut nb.cur_slp);
            std::mem::swap(&mut nb.prev_slp_wl, &mut nb.cur_slp_wl);
            std::mem::swap(&mut nb.prev_slp_den, &mut nb.cur_slp_den);
            std::mem::swap(&mut nb.prev_slp_sum, &mut nb.cur_slp_sum);
            // "Prevent locked instances from moving": a locked instance cell's next state is the
            // (now) current one — between the two rotations, as the reference does it.
            for k in 0..nb.cells.len() {
                let g = &self.gcells[nb.cells[k]];
                if g.is_instance() && g.locked {
                    nb.next_slp[k] = nb.cur_slp[k];
                    nb.next_slp_wl[k] = nb.cur_slp_wl[k];
                    nb.next_slp_den[k] = nb.cur_slp_den[k];
                    nb.next_slp_sum[k] = nb.cur_slp_sum[k];
                    nb.next[k] = nb.cur[k];
                }
            }
            std::mem::swap(&mut nb.cur_slp, &mut nb.next_slp);
            std::mem::swap(&mut nb.cur_slp_wl, &mut nb.next_slp_wl);
            std::mem::swap(&mut nb.cur_slp_den, &mut nb.next_slp_den);
            std::mem::swap(&mut nb.cur_slp_sum, &mut nb.next_slp_sum);
            std::mem::swap(&mut nb.cur, &mut nb.next);
            if let Some(io) = nb.io.as_mut() {
                io.commit_next(log, iter);
            }
            let denom = overflow_denominator(nb, iter, max_iter);
            nb.sum_overflow = nb.bg.overflow as f32 / denom;
            nb.sum_overflow_unscaled = nb.bg.overflow_unscaled as f32 / denom;
        }
        let hpwl = self.hpwl();
        let nb = &mut self.nbs[b];
        if iter == 0 || iter % 10 == 0 {
            let mut pct = 0.0f32;
            if nb.prev_reported_hpwl != 0 {
                pct = ((hpwl - nb.prev_reported_hpwl) as f64 / nb.prev_reported_hpwl as f64 * 100.0) as f32;
            }
            nb.prev_reported_hpwl = hpwl;
            nb.prev_reported_overflow_unscaled = nb.sum_overflow_unscaled;
            let group = nb.group.as_ref().map(|g| format!(" ({g})")).unwrap_or_default();
            if (iter == 0 || nb.reprint_header) && nb.group.is_none() {
                if iter == 0 {
                    log.info("GPL", 31, "HPWL: Half-Perimeter Wirelength");
                }
                log.report(format!("{:>9} | {:>8} | {:>13} | {:>8} | {:>9} | {:>5}", "Iteration", "Overflow", "HPWL (um)", "HPWL(%)", "Penalty", "Group"));
                log.report("---------------------------------------------------------------");
                nb.reprint_header = false;
            }
            log.report(format!("{iter:9} | {:8.4} | {} | {:+7.2}% | {} | {:>5}", nb.sum_overflow_unscaled, fmt_e(hpwl as f64 / f64::from(d.dbu), 6, 13), pct, fmt_e(f64::from(nb.density_penalty), 2, 9), group));
        }
        let scaled = (hpwl - self.nbs[b].prev_hpwl) as f32 / self.reference_hpwl;
        let phi = self.phi_coef(b, scaled);
        let nb = &mut self.nbs[b];
        nb.density_penalty *= phi;
        nb.prev_hpwl = hpwl;
        nb.peak_coordi_distance = nb.peak_coordi_distance.max(nb.coordi_distance);
        if iter > 50 && nb.min_sum_overflow > nb.sum_overflow_unscaled {
            nb.min_sum_overflow = nb.sum_overflow_unscaled;
            nb.hpwl_with_min_sum_overflow = nb.prev_hpwl as f32;
        }
    }

    /// `NesterovPlace::updateNextIter`: every region's update, the WA coefficient from their mean
    /// overflow, and the minimum-HPWL watermark the divergence revert returns to.
    fn np_update_next_iter(&mut self, log: &mut Log, d: &Design, iter: i32) {
        let mut total = 0.0f32;
        let mut total_unscaled = 0.0f32;
        for b in 0..self.nbs.len() {
            self.nb_update_next_iter(log, d, b, iter);
            total += self.nbs[b].sum_overflow;
            total_unscaled += self.nbs[b].sum_overflow_unscaled;
        }
        let n = self.nbs.len() as f32;
        self.average_overflow = total / n;
        self.average_overflow_unscaled = total_unscaled / n;
        self.update_wirelength_coef(self.average_overflow);
        self.overflow_update_is_stale = false;
        self.last_overflow_iter = iter;
        if !self.o.disable_revert_if_diverge {
            let hpwl = self.hpwl();
            if hpwl < self.min_hpwl && f64::from(self.average_overflow_unscaled) <= 0.25 {
                self.min_hpwl = hpwl;
                self.min_hpwl_overflow = self.average_overflow_unscaled;
                self.min_hpwl_iter = iter + 1;
                self.is_min_hpwl = true;
            } else {
                self.is_min_hpwl = false;
            }
        }
    }

    /// `saveSnapshot`.
    fn save_snapshot(&mut self, log: &mut Log, b: usize) {
        let nb = &mut self.nbs[b];
        if nb.is_converged {
            return;
        }
        nb.snapshot = nb.cur.clone();
        nb.snapshot_slp = nb.cur_slp.clone();
        nb.snapshot_slp_sum = nb.cur_slp_sum.clone();
        nb.snapshot_prev_slp_sum = nb.prev_slp_sum.clone();
        nb.snapshot_density_penalty = nb.density_penalty;
        nb.snapshot_step_length = nb.step_length;
        if let Some(io) = nb.io.as_mut() {
            io.save_snapshot(log);
        }
    }

    /// `revertToSnapshot`.
    fn revert_to_snapshot(&mut self, log: &mut Log, b: usize) {
        if self.nbs[b].is_converged {
            return;
        }
        {
            let nb = &mut self.nbs[b];
            nb.cur = nb.snapshot.clone();
            nb.cur_slp = nb.snapshot_slp.clone();
            nb.cur_slp_sum = nb.snapshot_slp_sum.clone();
            nb.prev_slp_sum = nb.snapshot_prev_slp_sum.clone();
            nb.density_penalty = nb.snapshot_density_penalty;
            nb.step_length = nb.snapshot_step_length;
            if let Some(io) = nb.io.as_mut() {
                io.revert_to_snapshot(log);
            }
        }
        let c = self.nbs[b].cur.clone();
        self.update_gcell_density_center_location(b, &c, IoIterate::Cur);
        self.update_density_field_bin(b);
        let nb = &mut self.nbs[b];
        nb.is_diverged = false;
        nb.prev_reported_hpwl = 0;
        nb.prev_reported_overflow_unscaled = 0.0;
    }

    /// `NesterovBase::checkDivergence`.
    fn check_divergence(&mut self, log: &mut Log, b: usize) -> bool {
        let nb = &mut self.nbs[b];
        if nb.sum_overflow_unscaled < 0.2f32 && nb.sum_overflow_unscaled - nb.min_sum_overflow >= 0.02f32 && nb.hpwl_with_min_sum_overflow * 1.2f32 < nb.prev_hpwl as f32 {
            nb.is_diverged = true;
            log.warn("GPL", 323, "Divergence detected between consecutive iterations");
        }
        if nb.prev_reported_overflow_unscaled > 0.0 && nb.prev_reported_hpwl > 0 {
            let change = nb.sum_overflow_unscaled - nb.prev_reported_overflow_unscaled;
            let increase = (nb.prev_hpwl - nb.prev_reported_hpwl) as f32 / nb.prev_reported_hpwl as f32;
            if change >= 0.05f32 && increase >= 0.25f32 {
                nb.is_diverged = true;
                log.warn("GPL", 324, format!("Divergence detected between reported values. Overflow change: {}, HPWL increase: {}%.", fmt_g(f64::from(change)), fmt_g(f64::from(increase * 100.0f32))));
            }
        }
        nb.is_diverged
    }

    /// `NesterovBase::resetMinSumOverflow`: see [`Nb::reset_min_sum_overflow`].
    fn reset_min_sum_overflow(&mut self, b: usize) {
        self.nbs[b].reset_min_sum_overflow();
    }

    /// `NesterovPlace::isDiverged`, the pin's rule (#11560: 4d5ef197aa, 50b3821003, 405fde5275,
    /// 4cdc53a902; unchanged 4155ac31..a6e7f507). Every region's divergence test; with none, the
    /// min-HPWL snapshot of every region is taken at a new minimum — only once routability is off,
    /// since it shares the routability snapshot's buffer. On a divergence, in order: the
    /// routability recovery ([`Self::try_routability_diverge_recovery`], resume); else, with a
    /// min-HPWL snapshot saved and fewer than 3 reverts, revert to it and RESUME (GPL-0998, then
    /// GPL-0999), momentum reset, and a further revert only after a new snapshot; else, after an
    /// earlier revert, revert once more and STOP (GPL-0997); else stop with GPL-0307 at the end.
    /// Before #11560 every divergence reverted and stopped.
    fn np_is_diverged(&mut self, log: &mut Log, d: &Design, s: &mut LoopSnapshots, cur_a: &mut f32, route: Option<&mut Routability<'_>>) -> DivergeAction {
        self.num_region_diverged = 0;
        for b in 0..self.nbs.len() {
            self.num_region_diverged += i32::from(self.check_divergence(log, b));
        }
        let routability_off = self.o.routability.is_none() || !self.routability_need;
        if self.num_region_diverged == 0 && self.is_min_hpwl && !self.o.disable_revert_if_diverge && routability_off {
            s.diverge_coef = (self.wl_coef_x, self.wl_coef_y);
            s.diverge_hpwl = self.min_hpwl;
            // the minimum's overflow and iteration go with the snapshot only now (#12297)
            self.diverge_snapshot_overflow = self.min_hpwl_overflow;
            self.diverge_snapshot_iter = self.min_hpwl_iter;
            for b in 0..self.nbs.len() {
                self.save_snapshot(log, b);
            }
            s.diverge_saved = true;
        }
        if self.num_region_diverged == 0 {
            return DivergeAction::None;
        }
        log.report(format!("Divergence occured in {} regions.", self.num_region_diverged));
        if !self.o.disable_revert_if_diverge && self.try_routability_diverge_recovery(log, d, s, cur_a, route) {
            self.num_region_diverged = 0;
            return DivergeAction::Resume;
        }
        match diverge_fallback(s, self.o.disable_revert_if_diverge) {
            DivergeFallback::RevertAndResume => {
                s.diverge_reverts += 1;
                log.warn("GPL", 998, format!("Divergence detected, reverting to snapshot with min hpwl and resuming ({} of {} reverts allowed).", s.diverge_reverts, MAX_DIVERGE_REVERTS));
                self.revert_to_diverge_snapshot(log, s);
                *cur_a = 1.0;
                s.diverge_saved = false;
                self.num_region_diverged = 0;
                DivergeAction::Resume
            }
            DivergeFallback::RevertAndStop => {
                log.warn("GPL", 997, "Divergence detected again, reverting to snapshot with min hpwl and stopping.");
                self.revert_to_diverge_snapshot(log, s);
                self.num_region_diverged = 0;
                DivergeAction::Stop
            }
            DivergeFallback::Error => {
                self.diverge = Some((307, "RePlAce divergence detected: Current overflow is low and increasing relative to minimum,and the HPWL has significantly worsened. Consider re-running with a smaller max_phi_cof value."));
                DivergeAction::Stop
            }
        }
    }

    /// `tryRoutabilityDivergeRecovery` (the pin's, #11560 + a8c132150a): with the routability
    /// snapshot saved and fewer than 2 attempts — and, once routability is off, no min-HPWL
    /// snapshot or revert yet (they share the buffer) — revert to the routability snapshot
    /// (GPL-0112): the sizes back to the minimum-congestion pass while routability is still on,
    /// routability off at the last attempt (at once when already off), the snapshot's WA
    /// coefficients, every region reverted with its minimum overflow forgotten, momentum reset, the
    /// settle wait and the HPWL minimum cleared.
    fn try_routability_diverge_recovery(&mut self, log: &mut Log, d: &Design, s: &mut LoopSnapshots, cur_a: &mut f32, route: Option<&mut Routability<'_>>) -> bool {
        let Some(attempt) = routability_recovery_attempt(s, self.routability_need) else {
            return false;
        };
        s.route_attempts = attempt;
        let last = s.route_attempts == MAX_ROUTABILITY_DIVERGE_ATTEMPTS;
        if self.routability_need {
            if let Some(r) = route {
                self.revert_to_min_congestion(log, d, &mut r.rb, r.common);
            }
        }
        if last {
            self.routability_need = false;
        }
        log.warn("GPL", 112, format!("Divergence detected, reverting to the routability snapshot (attempt {} of {}), further inflation {}.", s.route_attempts, MAX_ROUTABILITY_DIVERGE_ATTEMPTS, if last { "disabled" } else { "still allowed" }));
        self.wl_coef_x = s.route_coef.0;
        self.wl_coef_y = s.route_coef.1;
        self.update_wirelength_force_wa();
        for b in 0..self.nbs.len() {
            self.revert_to_snapshot(log, b);
            self.reset_min_sum_overflow(b);
        }
        self.overflow_update_is_stale = true;
        *cur_a = 1.0;
        self.routability_settle_wait_start_iter = -1;
        self.min_hpwl = i64::MAX;
        self.is_min_hpwl = false;
        true
    }

    /// `revertToDivergeSnapshot`: GPL-0999 with the minimum's iteration and overflow and the HPWL
    /// saved with the snapshot, its WA coefficients, every region reverted with its minimum
    /// overflow forgotten.
    fn revert_to_diverge_snapshot(&mut self, log: &mut Log, s: &LoopSnapshots) {
        log.warn("GPL", 999, format!("Revert to iter: {:4} overflow: {:.3} HPWL: {}", self.diverge_snapshot_iter, self.diverge_snapshot_overflow, s.diverge_hpwl));
        self.wl_coef_x = s.diverge_coef.0;
        self.wl_coef_y = s.diverge_coef.1;
        self.update_wirelength_force_wa();
        for b in 0..self.nbs.len() {
            self.revert_to_snapshot(log, b);
            self.reset_min_sum_overflow(b);
        }
        self.overflow_update_is_stale = true;
    }

    /// `NesterovBase::checkConvergence`: at the target overflow, the closing row (a region's named),
    /// GPL-1001 (the top level) or GPL-1016 (a region), GPL-1002..1009, the region's instance cells
    /// locked.
    fn check_convergence(&mut self, log: &mut Log, d: &Design, b: usize, iter: i32, route: &mut Option<&mut Routability<'_>>, route_iters: i32) -> Res<bool> {
        if self.nbs[b].is_converged {
            return Ok(true);
        }
        if self.nbs[b].sum_overflow_unscaled > self.o.overflow {
            return Ok(false);
        }
        let hpwl = self.hpwl();
        let nb = &self.nbs[b];
        let group = nb.group.clone().unwrap_or_default();
        log.report(format!("{iter:9} | {:8.4} | {} | {:>8} | {} | {:>5}", nb.sum_overflow_unscaled, fmt_e(hpwl as f64 / f64::from(d.dbu), 6, 13), "", fmt_e(f64::from(nb.density_penalty), 2, 9), group));
        log.report("---------------------------------------------------------------");
        match &nb.group {
            Some(g) => log.info("GPL", 1016, format!("Region '{g}' placement finished at iteration {iter}")),
            None => {
                log.info("GPL", 1001, format!("Global placement finished at iteration {iter}"));
                if self.o.routability.is_some() {
                    log.info("GPL", 1017, format!("Routability mode iteration count: {route_iters}"));
                }
            }
        }
        if let Some(r) = route.as_mut() {
            let io = nb_io_pin_writes(&mut self.nbs[b], log);
            r.router.write_io_pins(log, &io)?;
            let (locations, centres) = (placed_locations(r.common, self), self.std_centres());
            r.rb.calculate_rudy_tiles(log, &mut *r.router, &locations, &centres)?;
            r.rb.update_rudy_average(log, false);
            log.info("GPL", 1005, format!("Routability final weighted congestion: {:.4}", r.rb.rudy_average()));
        }
        let nb = &self.nbs[b];
        let nia = nesterov_insts_area(nb);
        log.info("GPL", 1002, format!("Placed Cell Area            {:10.4}", dbu_area(d, nia as f64)));
        log.info("GPL", 1003, format!("Available Free Area         {:10.4}", dbu_area(d, nb.white_space_area as f64)));
        log.info("GPL", 1004, format!("Minimum Feasible Density        {:.4} (cell_area / free_area)", nb.uniform_target_density));
        log.info("GPL", 1006, "  Suggested Target Densities:");
        let w = nb.white_space_area as f64;
        log.info("GPL", 1007, format!("    - For 90% usage of free space: {:.4}", nia as f64 / (w * 0.90)));
        log.info("GPL", 1008, format!("    - For 80% usage of free space: {:.4}", nia as f64 / (w * 0.80)));
        if nia as f64 / (w * 0.50) <= 1.0 {
            log.info("GPL", 1009, format!("    - For 50% usage of free space: {:.4}", nia as f64 / (w * 0.50)));
        }
        if nb.uniform_target_density > 0.95f32 {
            log.warn("GPL", 1015, format!("High uniform density (>{:.2}) may cause congestion or legalization issues.", nb.uniform_target_density));
        }
        for k in 0..self.nbs[b].cells.len() {
            let gi = self.nbs[b].cells[k];
            if self.gcells[gi].is_instance() {
                self.gcells[gi].locked = true;
            }
        }
        self.nbs[b].is_converged = true;
        Ok(true)
    }

    /// `NesterovPlace::isConverged`: every region asked, in order; converged when all are.
    fn np_is_converged(&mut self, log: &mut Log, d: &Design, iter: i32, route: &mut Option<&mut Routability<'_>>, route_iters: i32) -> Res<bool> {
        let mut converged = 0;
        for b in 0..self.nbs.len() {
            converged += usize::from(self.check_convergence(log, d, b, iter, route, route_iters)?);
        }
        Ok(converged == self.nbs.len())
    }

    /// `isPlacementSettled`: every region's last step at most 0.6 of its largest — and some step
    /// taken.
    fn is_placement_settled(&self) -> bool {
        self.nbs.iter().all(|nb| nb.peak_coordi_distance > 0.0 && nb.coordi_distance <= SETTLE_FRACTION * nb.peak_coordi_distance)
    }

    /// `getWorstSettleRatio`: the largest over the regions of the last step over the largest step
    /// (1 for a region that has taken no step).
    fn worst_settle_ratio(&self) -> f32 {
        self.nbs.iter().map(|nb| if nb.peak_coordi_distance <= 0.0 { 1.0f32 } else { nb.coordi_distance / nb.peak_coordi_distance }).fold(0.0f32, f32::max)
    }

    /// `runRoutability`'s settle wait, the pin's rule (upstream d5336340f4 + 81764ed411's wording,
    /// unchanged 4155ac31..a6e7f507): routability's end is reached (`active`) but the cells still
    /// move — the first such iteration starts the wait (GPL-0099); the first settled one after a
    /// wait ends it (GPL-0103, the extra iterations counted from the wait's start). Only logs and
    /// the wait's start change: the trigger itself is `settled`.
    fn routability_settle_wait(&mut self, log: &mut Log, iter: i32, active: bool, settled: bool) {
        let (start, event) = settle_wait_step(self.routability_settle_wait_start_iter, iter, active, settled);
        self.routability_settle_wait_start_iter = start;
        match event {
            SettleWait::Started => log.info("GPL", 99, format!("Routability end extended at iter = {}: overflow {:.4} reached {:.4}, but cells are still moving at {:.0}% of peak displacement (waiting for {:.0}%).", iter + 1, self.average_overflow_unscaled, self.o.routability_end_overflow, f64::from(self.worst_settle_ratio() * 100.0f32), f64::from(SETTLE_FRACTION * 100.0f32))),
            SettleWait::Finished(extra) => log.info("GPL", 103, format!("Routability end extension finished at iter = {} after {extra} extra iterations: overflow {:.4}, cells moving at {:.0}% of peak displacement.", iter + 1, self.average_overflow_unscaled, f64::from(self.worst_settle_ratio() * 100.0f32))),
            SettleWait::Nothing => {}
        }
    }

    /// The density centre of every standard (non-macro) instance cell, region by region —
    /// `markTilesWithMovableArea`'s points.
    fn std_centres(&self) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        for nb in &self.nbs {
            for &gi in &nb.cells {
                let g = &self.gcells[gi];
                if g.is_instance() && !g.macro_ {
                    out.push((g.d_cx(), g.d_cy()));
                }
            }
        }
        out
    }
}

/// Timing-driven placement across the loop: `TimingBase`'s state, the router (the database's
/// resizer), the placer's instances it extends, and the design as it stands.
pub struct TimingDriven<'a> {
    pub state: crate::timing_driven::TdState,
    /// The resizer session and the placer's instances; `None` with routability-driven placement,
    /// whose state holds the same ones (one database, one placer).
    pub router: Option<&'a mut dyn Router>,
    pub common: Option<&'a mut Common>,
    pub design: Design,
    pub pad_right: i32,
}

/// `fixPointers`, the pin's rule (upstream 62f47d8e56, unchanged 4155ac31..a6e7f507): a cell's
/// terminal that has a placer pin (`db_iterm_to_index_map_`) but now sits on a net with no placer
/// net (the resizer moved it to one gpl does not place: a supply or special net) is GPL-0335; a
/// terminal on no net is skipped. Before the pin the pin was silently kept on its old net.
fn pin_on_unplaced_net(has_gpin: bool, net_has_gnet: bool) -> bool {
    has_gpin && !net_has_gnet
}

/// `NesterovBaseCommon::createCbkGCell` for an instance the resizer creates and removes again in
/// the same call (`inDbInstCreate` … `inDbInstDestroy`; repair_design's `fanout1` that
/// `fullyRebuffer` then removes): the callback still makes its cell — `Instance(db_inst)` at
/// creation, an unplaced instance at the origin, padded since it is not fixed (`copyDbLocation`),
/// its area on `delta_area_`, the gcell appended to its region with every per-cell vector — and
/// `destroyCbkGCell` swap-pops it again, so it moves the cells after it and counts in GPL-0109's
/// created and deleted. Returns the padded instance and the cell's box once the resizer has
/// placed it (`moveGCell`: the database box, unpadded); `None` for a macro (`getType().isBlock()`,
/// or more than six rows tall).
/// The database instance is gone, so the cell's instance names none.
fn create_cbk_gcell_gone(m: &crate::timing_driven::EventMaster, pad_left: i32, pad_right: i32, site_x: i32, site_y: i32) -> Option<(crate::placer_base::Instance, crate::placer_base::Rect)> {
    const ROW_LIMIT: i32 = 6;
    if m.is_block || m.height > ROW_LIMIT * site_y {
        return None;
    }
    let inst = crate::placer_base::Instance { db: None, lx: -pad_left * site_x, ly: 0, ux: m.width + pad_right * site_x, uy: m.height, fixed: false, macro_: false, locked: false, db_off_x: 0, db_off_y: 0 };
    Some((inst, crate::placer_base::Rect { lx: 0, ly: 0, ux: m.width, uy: m.height }))
}

/// Where each common cell is: its region and its slot in it, or its place among a region's removed
/// fillers (`db_inst_to_nb_index_`, the cells' handles).
struct CellSlots {
    cells: Vec<Option<(usize, usize)>>,
    fillers: HashMap<usize, (usize, usize)>,
}

impl CellSlots {
    fn of(nbs: &[Nb], cells: usize) -> CellSlots {
        let mut s = CellSlots { cells: vec![None; cells], fillers: HashMap::new() };
        for (b, nb) in nbs.iter().enumerate() {
            for (i, &g) in nb.cells.iter().enumerate() {
                s.cells[g] = Some((b, i));
            }
            for (k, f) in nb.removed_fillers.iter().enumerate() {
                s.fillers.insert(f.cell, (b, k));
            }
        }
        s
    }

    /// `VYGES_GPL_CHECK_ABSORB`: the slots kept through the edits are those of the regions.
    fn check(&self, nbs: &[Nb]) {
        if std::env::var_os("VYGES_GPL_CHECK_ABSORB").is_some() {
            let fresh = CellSlots::of(nbs, self.cells.len());
            assert!(fresh.cells == self.cells && fresh.fillers == self.fillers, "absorb_netlist: the kept cell slots differ from the regions'");
            eprintln!("VYGABSORB|{} cells|{} removed fillers|same", self.cells.len(), self.fillers.len());
        }
    }
}

/// What a netlist edit added: each new instance cell and the region it joins; the cells created
/// and deleted; the area they added (`delta_area_`).
struct Absorbed {
    new_cells: Vec<(usize, usize)>,
    created: i32,
    deleted: i32,
    delta_area: i64,
}

impl Nesterov {
    /// The resizer's edits taken in, as the database callbacks and `fixPointers` take them: the
    /// callbacks in the order the database raised them (`events`, the observer log) — an
    /// instance created a cell (`createCbkGCell`: the placer instance, padded, at its database box
    /// — `moveGCell`), appended to its region; an instance destroyed swap-popped from each region
    /// and from the common cells (`destroyCbkGCell`); a net created or destroyed likewise — then
    /// the new pins, then every cell's pins (its terminals in order), every pin's cell and net,
    /// and every net's pins (its terminals, then its ports) again from the design. An instance
    /// resized, or created and destroyed in the one call, is refused.
    fn absorb_netlist(&mut self, log: &mut Log, old: &Design, new: &Design, report: &crate::timing_driven::ResizeReport, c: &mut Common, pad_right: i32) -> Res<Absorbed> {
        let events = &report.events;
        let new_ix: HashMap<&str, usize> = new.insts.iter().enumerate().map(|(i, x)| (x.name.as_str(), i)).collect();
        let old_names: std::collections::HashSet<&str> = old.insts.iter().map(|x| x.name.as_str()).collect();
        let destroyed: std::collections::HashSet<&str> = events.iter().filter_map(|e| e.strip_prefix("inst_destroy|")).collect();
        let swapped: std::collections::HashSet<&str> = events.iter().filter_map(|e| e.strip_prefix("swap_after|")).filter_map(|e| e.split('|').next()).collect();
        // each instance cell by its instance's name (`db_inst_to_nbc_index_map_`), and back
        let mut cell_of: HashMap<&str, usize> = HashMap::new();
        let mut cell_name: Vec<Option<&str>> = vec![None; self.gcells.len()];
        for (gi, g) in self.gcells.iter().enumerate() {
            let Some(k) = g.inst else { continue };
            let Some(db) = c.insts[k].db else { continue };
            let name = old.insts[db].name.as_str();
            if !g.members.is_empty() && g.members.iter().any(|&m| c.insts[m].db.is_some_and(|d| destroyed.contains(old.insts[d].name.as_str()))) {
                return refuse(format!("{name}: a cluster member the resizer removed is not modelled"));
            }
            cell_of.insert(name, gi);
            cell_name[gi] = Some(name);
        }
        let mut slots = CellSlots::of(&self.nbs, self.gcells.len());
        // the pins' instances in the new design
        let to_new: Vec<u32> = old.insts.iter().map(|x| new_ix.get(x.name.as_str()).map_or(GONE, |&n| n as u32)).collect();
        let mut key_ix = rekey_pins(&mut self.pin_keys, &to_new);
        let port_ix: HashMap<String, usize> = self.pin_keys.iter().enumerate().filter_map(|(i, k)| if let PinKey::Port(n) = k { Some((n.clone(), i)) } else { None }).collect();
        // each surviving instance on its index in the new design (a destroyed one loses it below)
        for i in c.insts.iter_mut() {
            let Some(k) = i.db else { continue };
            let o = &old.insts[k];
            match new_ix.get(o.name.as_str()) {
                None if destroyed.contains(o.name.as_str()) => {}
                None => return refuse(format!("{}: an instance the resizer removed without a callback is not modelled", o.name)),
                Some(&n) if new.insts[n].master != o.master && !swapped.contains(o.name.as_str()) => return refuse(format!("{}: an instance the resizer resized is not modelled", o.name)),
                Some(&n) => i.db = Some(n),
            }
        }
        let mut out = Absorbed { new_cells: Vec::new(), created: 0, deleted: 0, delta_area: 0 };
        let pad_left = self.o.pad_left;
        // the gnets by their nets' ids (`dbNet*`: a rename keeps it), as the callbacks keep them
        if report.net_ids_before.len() != old.nets.len() {
            return refuse("the design's nets are not the block's: net ids unaligned");
        }
        let mut net_ids: Vec<u32> = c.nets.iter().map(|e| report.net_ids_before[e.0]).collect();
        // `db_net_to_index_map_`
        let mut gnet_of_id: HashMap<u32, usize> = net_ids.iter().enumerate().map(|(g, &id)| (id, g)).collect();
        let new_net_of_id: HashMap<u32, usize> = report.net_ids_after.iter().enumerate().map(|(k, &id)| (id, k)).collect();
        let event_id = |f: &[&str]| f.last().and_then(|x| x.parse::<u32>().ok());
        let mut created: Vec<(&str, usize)> = Vec::new();
        // the instances created in this call that are gone by its end, by their current master
        let mut gone_master: HashMap<String, String> = HashMap::new();
        for ev in events {
            let f: Vec<&str> = ev.split('|').collect();
            match f.as_slice() {
                ["inst_create", name, ..] => {
                    let (inst, b, group) = match new_ix.get(name) {
                        Some(&k) => {
                            let di = &new.insts[k];
                            if !di.core_auto_placeable {
                                continue;
                            }
                            // `Instance(db_inst)` (`copyDbLocation`: padded) → `GCell(inst)`
                            let mut inst = crate::placer_base::Instance { db: Some(k), fixed: di.fixed, macro_: di.master_is_block, ..Default::default() };
                            inst.copy_db_location(di.bbox, pad_left, pad_right, c.site_x);
                            (inst, di.bbox, di.group.map(|g| new.groups[g].name.as_str()))
                        }
                        None => {
                            let master = f.get(2).copied().unwrap_or_default();
                            let Some(m) = report.event_masters.get(master) else { return refuse(format!("{name}: the master of an instance the resizer created and removed in one call was not read")) };
                            if !m.core_auto_placeable {
                                continue;
                            }
                            if !new.groups.is_empty() {
                                return refuse(format!("{name}: the region of an instance the resizer created and removed in one call is not modelled"));
                            }
                            let Some((inst, b)) = create_cbk_gcell_gone(m, pad_left, pad_right, c.site_x, c.site_y) else { return refuse(format!("{name}: a macro the resizer created and removed in one call is not modelled")) };
                            gone_master.insert(name.to_string(), master.to_string());
                            (inst, b, None)
                        }
                    };
                    out.delta_area += i64::from(inst.ux - inst.lx) * i64::from(inst.uy - inst.ly);
                    c.insts.push(inst.clone());
                    let ck = c.insts.len() - 1;
                    // `moveGCell` on the resizer's `setLocation` (the buffer placed right after it is
                    // made): every box the database's, unpadded
                    let gi = self.gcells.len();
                    self.gcells.push(GCell { inst: Some(ck), macro_: inst.macro_, lx: b.lx, ly: b.ly, ux: b.ux, uy: b.uy, dlx: b.lx, dly: b.ly, dux: b.ux, duy: b.uy, ..GCell::default() });
                    // `NesterovBaseCommon::createCbkGCell`: the min-RC size is the new cell's box
                    if self.min_rc_cell_size.len() + 1 == self.gcells.len() {
                        self.min_rc_cell_size.push((b.ux - b.lx, b.uy - b.ly));
                    }
                    let nb = match group {
                        None => self.nbs.iter().position(|nb| nb.group.is_none()),
                        Some(g) => self.nbs.iter().position(|nb| nb.group.as_deref() == Some(g)),
                    };
                    let Some(b) = nb else { return refuse(format!("{name}: a new instance outside the placer's regions is not modelled")) };
                    // `NesterovBase::createCbkGCell`: appended, with every per-cell vector
                    slots.cells.push(Some((b, self.nbs[b].cells.len())));
                    self.nbs[b].append_cell(gi);
                    cell_of.insert(name, gi);
                    cell_name.push(Some(name));
                    created.push((name, b));
                    out.created += 1;
                }
                ["inst_destroy", name] => {
                    let Some(gi) = cell_of.remove(*name) else { continue };
                    if let Some((b, i)) = slots.cells[gi].take() {
                        self.nbs[b].destroy_cell(i);
                        if let Some(&moved) = self.nbs[b].cells.get(i) {
                            slots.cells[moved] = Some((b, i));
                        }
                    }
                    // `NesterovBaseCommon::destroyCbkGCell`: the cell's area off `delta_area_`, the
                    // last cell swapped into its slot
                    let g = &self.gcells[gi];
                    out.delta_area -= i64::from(g.dx()) * i64::from(g.dy());
                    out.deleted += 1;
                    for p in g.pins.clone() {
                        self.gpins[p].gcell = None;
                    }
                    if let Some(k) = g.inst {
                        c.insts[k].db = None;
                    }
                    let last = self.gcells.len() - 1;
                    if self.min_rc_cell_size.len() == self.gcells.len() {
                        self.min_rc_cell_size.swap_remove(gi);
                    }
                    self.gcells.swap_remove(gi);
                    slots.cells.swap_remove(gi);
                    cell_name.swap_remove(gi);
                    if gi != last {
                        self.renumber_cell(last, gi, &mut slots);
                        if let Some(n) = cell_name[gi] {
                            cell_of.insert(n, gi);
                        }
                    }
                }
                // `nesterovDbCbk::inDbInstSwapMasterAfter` → `NesterovBaseCommon::resizeGCell`:
                // each instance's padded box from the database (`copyDbLocation`), the cell's boxes
                // on it (`updateLocations`: one instance, density box = box), the area change on
                // `delta_area_`. The pins keep their offsets; the regions' coordinates are untouched.
                ["swap_before", name, _, to, ..] => {
                    if let Some(m) = gone_master.get_mut(*name) {
                        *m = to.to_string();
                    }
                }
                ["swap_after", name, ..] => {
                    let Some(&gi) = cell_of.get(*name) else { continue };
                    if !self.gcells[gi].members.is_empty() {
                        return refuse(format!("{name}: a resized placement-cluster member is not modelled"));
                    }
                    let Some(k) = self.gcells[gi].inst else { continue };
                    let prev = i64::from(self.gcells[gi].dx()) * i64::from(self.gcells[gi].dy());
                    if let Some(master) = gone_master.get(*name) {
                        // created and removed in this call: the new master's box where the cell is
                        let Some(m) = report.event_masters.get(master) else { return refuse(format!("{name}: the master of an instance the resizer created and removed in one call was not read")) };
                        let g = &self.gcells[gi];
                        let inst = &mut c.insts[k];
                        (inst.lx, inst.ly, inst.ux, inst.uy) = (g.lx, g.ly, g.lx + m.width + (pad_left + pad_right) * c.site_x, g.ly + m.height);
                    } else {
                        let Some(db) = c.insts[k].db else { continue };
                        let di = &new.insts[db];
                        c.insts[k].copy_db_location(di.bbox, pad_left, pad_right, c.site_x);
                    }
                    let inst = &c.insts[k];
                    let (lx, ly, ux, uy) = (inst.lx, inst.ly, inst.ux, inst.uy);
                    let g = &mut self.gcells[gi];
                    (g.lx, g.ly, g.ux, g.uy) = (lx, ly, ux, uy);
                    (g.dlx, g.dly, g.dux, g.duy) = (lx, ly, ux, uy);
                    out.delta_area += i64::from(g.dx()) * i64::from(g.dy()) - prev;
                }
                ["net_create", name, _] => {
                    let Some(id) = event_id(&f) else { return refuse(format!("{name}: a net callback without its id")) };
                    // `createGNet`: a signal or clock net (a net gone again by the call's end is a
                    // resizer net: a signal)
                    if new_net_of_id.get(&id).is_none_or(|&k| new.nets[k].signal_or_clock) && !gnet_of_id.contains_key(&id) {
                        gnet_of_id.insert(id, net_ids.len());
                        net_ids.push(id);
                        self.gnets.push(GNet { custom_weight: 1.0, timing_weight: 1.0, ..GNet::default() });
                        c.nets.push((usize::MAX, 0));
                    }
                }
                ["net_destroy", name, _, _] => {
                    let Some(id) = event_id(&f) else { return refuse(format!("{name}: a net callback without its id")) };
                    // `destroyCbkGNet`: the last gnet swapped into its slot
                    if let Some(g) = gnet_of_id.remove(&id) {
                        net_ids.swap_remove(g);
                        if let Some(&moved) = net_ids.get(g) {
                            gnet_of_id.insert(moved, g);
                        }
                        self.gnets.swap_remove(g);
                        c.nets.swap_remove(g);
                    }
                }
                _ => {}
            }
        }
        out.new_cells = created.iter().filter_map(|&(n, b)| cell_of.get(n).map(|&gi| (b, gi))).collect();
        slots.check(&self.nbs);
        // nets: each gnet on its net in the new design
        let mut gnet_of_design: HashMap<usize, usize> = HashMap::new();
        for (g, id) in net_ids.iter().enumerate() {
            let Some(&n) = new_net_of_id.get(id) else { return refuse(format!("net id {id}: a net the resizer removed without a callback is not modelled")) };
            c.nets[g].0 = n;
            gnet_of_design.insert(n, g);
        }
        if let Some(n) = new.nets.iter().enumerate().find(|(k, n)| n.signal_or_clock && !gnet_of_design.contains_key(k)) {
            return refuse(format!("{}: a net the resizer created without a callback is not modelled", n.1.name));
        }
        // pins: the new instances' terminals appended (`createCbkITerm`), in their order
        type Term<'a> = (usize, &'a str, Option<crate::placer_base::Rect>);
        let mut inst_terms: HashMap<usize, Vec<Term<'_>>> = HashMap::new();
        for n in new.nets.iter().filter(|n| n.signal_or_clock) {
            for t in &n.iterms {
                inst_terms.entry(t.inst).or_default().push((t.order, t.mterm.as_str(), t.shape));
            }
        }
        for v in inst_terms.values_mut() {
            v.sort_by_key(|x| x.0);
        }
        // every terminal on any net, in its instance's order: `fixPointers` reads them all
        let mut all_terms: HashMap<usize, Vec<(usize, usize, &str)>> = HashMap::new();
        for (k, n) in new.nets.iter().enumerate() {
            for t in &n.iterms {
                all_terms.entry(t.inst).or_default().push((t.order, k, t.mterm.as_str()));
            }
        }
        for v in all_terms.values_mut() {
            v.sort_by_key(|x| x.0);
        }
        let cell_of_db: HashMap<usize, usize> = self.gcells.iter().enumerate().filter_map(|(gi, g)| g.inst.and_then(|k| c.insts[k].db).map(|db| (db, gi))).collect();
        for (k, di) in new.insts.iter().enumerate() {
            if old_names.contains(di.name.as_str()) {
                continue;
            }
            for &(_, mterm, shape) in inst_terms.get(&k).map(Vec::as_slice).unwrap_or(&[]) {
                let (off_x, off_y, cx, cy) = crate::initial_place::iterm_pin(new, k, shape);
                let term = self.terms.id(mterm);
                key_ix.insert((k as u32, term), self.gpins.len());
                self.pin_keys.push(PinKey::Inst(k as u32, term));
                self.gpins.push(GPin { cx, cy, off_x, off_y, gcell: cell_of_db.get(&k).copied(), ..GPin::default() });
                self.pin_net.push(0);
            }
        }
        // `fixPointers`: the cells' pins, the pins' cells and nets, the nets' pins
        for gi in 0..self.gcells.len() {
            let Some(k) = self.gcells[gi].inst else { continue };
            let members = if self.gcells[gi].members.is_empty() { vec![k] } else { self.gcells[gi].members.clone() };
            let mut pins = Vec::new();
            for m in members {
                let Some(db) = c.insts[m].db else { continue };
                let name = &new.insts[db].name;
                for &(_, k, mterm) in all_terms.get(&db).map(Vec::as_slice).unwrap_or(&[]) {
                    if let Some(&p) = key_ix.get(&(db as u32, self.terms.id(mterm))) {
                        if pin_on_unplaced_net(true, gnet_of_design.contains_key(&k)) {
                            let n = &new.nets[k];
                            return log.error("GPL", 335, format!("Pin {name}/{mterm} is on net {} ({}), which global placement does not place.", n.name, n.sig_type));
                        }
                        pins.push(p);
                        self.gpins[p].gcell = Some(gi);
                    }
                }
            }
            self.gcells[gi].pins = pins;
        }
        for (k, n) in new.nets.iter().enumerate() {
            let Some(&g) = gnet_of_design.get(&k) else { continue };
            let mut pins = Vec::new();
            for t in &n.iterms {
                if let Some(&p) = key_ix.get(&(t.inst as u32, self.terms.id(&t.mterm))) {
                    pins.push(p);
                    self.pin_net[p] = g;
                }
            }
            for b in &n.bterms {
                if let Some(&p) = port_ix.get(&b.name) {
                    pins.push(p);
                    self.pin_net[p] = g;
                }
            }
            c.nets[g].1 = pins.len();
            self.gnets[g].pins = pins;
        }
        c.pins = self.gpins.len();
        Ok(out)
    }

    /// The common cell `from` now at `to` (swapped into a destroyed cell's slot): every index
    /// that names it — its region's slot, its pins' cells, a removed filler's cell — by the maps the
    /// reference keeps (`updateHandle`), not by passes over every cell and pin per removed instance.
    /// `slots` already has it at `to`.
    fn renumber_cell(&mut self, from: usize, to: usize, slots: &mut CellSlots) {
        if let Some((b, i)) = slots.cells[to] {
            self.nbs[b].cells[i] = to;
        }
        if let Some((b, k)) = slots.fillers.remove(&from) {
            self.nbs[b].removed_fillers[k].cell = to;
            slots.fillers.insert(to, (b, k));
        }
        for &p in &self.gcells[to].pins {
            if self.gpins[p].gcell == Some(from) {
                self.gpins[p].gcell = Some(to);
            }
        }
    }

    /// `NesterovBase::updateGCellState` for each new cell of region `b`: its pins at the
    /// database's terminals, its density size, inside the bins, and its slots (current, look-ahead,
    /// previous) at its density centre. Its gradients are left to `refreshCurGradients`, once the
    /// whole repair has landed (upstream: the prev slot needs no seeding, `updateNextIter` rotates
    /// it out before it is read).
    fn update_gcell_state(&mut self, b: usize, cells: &[usize]) {
        let want: std::collections::HashSet<usize> = cells.iter().copied().collect();
        let at: HashMap<usize, usize> = self.nbs[b].cells.iter().enumerate().filter(|(_, g)| want.contains(g)).map(|(i, &g)| (g, i)).collect();
        for &gi in cells {
            let Some(&i) = at.get(&gi) else { continue };
            update_density_size_one(&mut self.gcells[gi], &self.nbs[b]);
            self.update_density_coordi_layout_inside(b, i);
            let g = &self.gcells[gi];
            let (dcx, dcy) = (g.d_cx(), g.d_cy());
            for k in 0..g.pins.len() {
                let p = self.gcells[gi].pins[k];
                self.gpins[p].cx = dcx + self.gpins[p].off_x;
                self.gpins[p].cy = dcy + self.gpins[p].off_y;
            }
            let pt = FloatPoint::new(dcx as f32, dcy as f32);
            {
                let nb = &mut self.nbs[b];
                nb.cur_slp[i] = pt;
                nb.prev_slp[i] = pt;
                nb.cur[i] = pt;
                // #12214 (f52ff7b14e, in the f11b4276 pin): the snapshot slots too, so a revert
                // after the pass puts a new cell where it was made (our snapshot vectors exist
                // only once a snapshot was taken; upstream sizes them at init)
                if nb.snapshot.len() > i {
                    nb.snapshot[i] = pt;
                    nb.snapshot_slp[i] = pt;
                }
            }
        }
    }

    /// `refreshCurGradients` (upstream after a non-virtual timing-driven pass): every gradient at
    /// the look-ahead point on the repaired netlist, in `init`'s order — each region's density
    /// centres there and its field, the WA forces, then each region's current gradients.
    fn refresh_cur_gradients(&mut self) {
        for b in 0..self.nbs.len() {
            let c = self.nbs[b].cur_slp.clone();
            self.update_gcell_density_center_location(b, &c, IoIterate::Cur);
            self.update_density_field_bin(b);
        }
        self.update_wirelength_force_wa();
        for b in 0..self.nbs.len() {
            self.np_update_gradient(b, Slot::Cur);
        }
    }

    /// `executeTimingDriven`'s weights: the worst nets (by slack, ties by block order), the worst
    /// slack (GPL-0106); every net with more than one pin weighted from its driver's slack. False
    /// when there are no slacks (GPL-0105, GPL-0102).
    fn timing_weights(&mut self, log: &mut Log, slacks: &[(String, f32)], c: &Common, design: &Design, st: &crate::timing_driven::TdState) -> bool {
        // `findResizeSlacks1`: an unconstrained net (its slack fuzzy-infinite) is neither ranked
        // nor weighted — it is not in the slack map at all
        let slacks: Vec<(String, f32)> = slacks.iter().filter(|(_, s)| !crate::timing_driven::fuzzy_inf(*s)).cloned().collect();
        let slacks = slacks.as_slice();
        let worst = crate::timing_driven::worst_slack_nets(slacks, st.nets_percentage);
        if worst.is_empty() {
            log.warn("GPL", 105, "Timing-driven: no net slacks found. Timing-driven mode disabled.");
            return false;
        }
        // the ramp runs from the anchor's slack up to the best slack still in the worst set
        let anchor = crate::timing_driven::slack_ramp_anchor_index(worst.len(), st.nets_percentage);
        let worst_slack = slacks[worst[0]].1;
        let slack_min = slacks[worst[anchor]].1;
        let slack_max = slacks[*worst.last().expect("a worst net")].1;
        if crate::timing_driven::fuzzy_inf(worst_slack) {
            log.warn("GPL", 102, "Timing-driven: no slacks found. Timing-driven mode disabled.");
            return false;
        }
        log.info("GPL", 106, format!("Timing-driven: worst slack {}", crate::timing_driven::fmt_float(worst_slack)));
        log.debug("GPL", "timing", 1, || format!("Timing-driven: weight ramp {} to {}, anchored on net {} of {}.", crate::timing_driven::fmt_float(slack_min), crate::timing_driven::fmt_float(slack_max), anchor + 1, worst.len()));
        let by_name: HashMap<&str, f32> = slacks.iter().map(|(n, s)| (n.as_str(), *s)).collect();
        let mut weighted = 0;
        for (g, gnet) in self.gnets.iter_mut().enumerate() {
            gnet.timing_weight = 1.0;
            if gnet.pins.len() > 1 {
                let name = design.nets[c.nets[g].0].name.as_str();
                let Some(&s) = by_name.get(name) else { continue };
                if s < slack_max {
                    gnet.timing_weight = crate::timing_driven::compute_timing_net_weight(s, slack_min, slack_max, st.net_weight_max);
                    weighted += 1;
                }
                let total = gnet.total_weight();
                log.debug("GPL", "timing", 1, || format!("net:{name} slack:{} weight:{}", crate::timing_driven::fmt_float(s), crate::timing_driven::fmt_float(total)));
            }
        }
        log.debug("GPL", "timing", 1, || format!("Timing-driven: weighted {weighted} nets."));
        true
    }

    /// `NesterovPlace::runTimingDriven` at an overflow that triggers a reweight (outside a
    /// routability iteration): GPL-0100/0101, the resizer's repair and slacks, the edits taken in,
    /// the weights; then each region's new cells set up, its target density from the area the
    /// resizer added (GPL-0107..0110) and the minimum-HPWL snapshot moved here when overflow is
    /// at most 0.25. A virtual iteration (the resizer's changes rolled back) is refused.
    #[allow(clippy::too_many_arguments)]
    fn run_timing_driven(&mut self, log: &mut Log, d: &Design, td: &mut TimingDriven<'_>, route: Option<&mut Routability<'_>>, iter: i32, td_count: &mut i32, td_delta: &mut i64) -> Res<()> {
        if !td.state.enabled || !td.state.is_overflow_trigger(self.average_overflow_unscaled) {
            return Ok(());
        }
        let (router, common, rb): (&mut dyn Router, &mut Common, Option<&mut RouteBase>) = match route {
            Some(r) => (&mut *r.router, &mut *r.common, Some(&mut r.rb)),
            None => (td.router.as_deref_mut().expect("timing-driven placement alone holds its own router"), td.common.as_deref_mut().expect("timing-driven placement alone holds its own instances"), None),
        };
        let virtual_td = self.average_overflow_unscaled > td.state.keep_resize_below_overflow;
        if virtual_td {
            return refuse("a virtual timing-driven iteration (the resizer's changes rolled back) is not modelled");
        }
        // `updateDb`: the instances go with each resizer call below; the IO pins here
        let io = io_pin_writes(self, log);
        router.write_io_pins(log, &io)?;
        // `ClockBase::executeVirtualCts` on the database's locations (`updateDb` first)
        if let Some(fraction) = td.state.virtual_cts {
            let locations = placed_locations(common, self);
            if router.virtual_cts(log, &locations, fraction)? {
                td.state.virtual_cts_count += 1;
                log.info("GPL", 164, format!("Virtual CTS iteration {}, overflow: {:.3}.", td.state.virtual_cts_count, self.average_overflow_unscaled));
            }
        }
        td.state.counter += 1;
        log.info("GPL", 100, format!("Timing-driven iteration {}/{}, virtual: {}.", td.state.counter, td.state.overflows.len(), virtual_td));
        let hpwl = self.hpwl();
        log.info("GPL", 101, format!("   Iter: {}, overflow: {:.3}, keep resizer changes at: {}, HPWL: {}", iter + 1, self.average_overflow_unscaled, crate::timing_driven::fmt_float(td.state.keep_resize_below_overflow), hpwl));
        let nbc_before = self.gcells.iter().filter(|g| g.is_instance()).count() as i32;
        // the regions' INSTANCE cells (fillers and IO pins are not the repair's)
        let nb_before: usize = self.nbs.iter().map(|nb| nb.cells.iter().filter(|&&gi| self.gcells[gi].is_instance()).count()).sum();
        let repair = td.state.counter == td.state.overflows.len() as i32 && td.state.repair_timing;
        let locations = placed_locations(common, self);
        let report = router.find_resize_slacks(log, &locations, repair, td.state.repair_tns_end_percent)?;
        for l in &report.lines {
            log.relay(l);
        }
        let absorbed = self.absorb_netlist(log, &td.design, &report.design, &report, common, td.pad_right)?;
        crate::stage("gpl:absorbed");
        td.design = report.design;
        let proceed = self.timing_weights(log, &report.slacks, common, &td.design, &td.state);
        crate::stage("gpl:timing_weights");
        // `routability_need` stays up until routability's last pass; only after it does a pass
        // keep routability's inflation and inflate its own new cells (before their state is set
        // up). A virtual pass is refused above, so `!virtual_td` holds here.
        let retained_inflation = self.o.routability.is_some() && !self.routability_need;
        // nothing to inflate without new cells, or in a block with no nets
        if retained_inflation && !absorbed.new_cells.is_empty() && !td.design.nets.is_empty() {
            let rb = rb.expect("routability-driven placement holds its route base");
            self.inflate_new_cells(log, d, rb, &mut *router, common, &absorbed.new_cells)?;
        }
        self.nbs[0].reprint_header = true;
        *td_count += 1;
        let nbc_delta = absorbed.created - absorbed.deleted;
        *td_delta += absorbed.delta_area;
        let nb_after: usize = self.nbs.iter().map(|nb| nb.cells.iter().filter(|&&gi| self.gcells[gi].is_instance()).count()).sum();
        let nb_delta = nb_after as i32 - nb_before as i32;
        if nb_delta != nbc_delta {
            log.warn("GPL", 92, format!("Mismatch in #cells between central object and all regions. NesterovBaseCommon: {nbc_delta}, Summing all regions: {nb_delta}"));
        }
        let mut delta_area = absorbed.delta_area;
        let mut created = absorbed.created;
        for b in 0..self.nbs.len() {
            let cells: Vec<usize> = absorbed.new_cells.iter().filter(|x| x.0 == b).map(|x| x.1).collect();
            self.update_gcell_state(b, &cells);
            let previous_area = nesterov_insts_area(&self.nbs[b]);
            if retained_inflation {
                // the inflation needs the region's live area, not the repair's delta
                self.update_timing_driven_density(log, d, b)?;
            } else {
                let nb = &self.nbs[b];
                let density = (delta_area + nesterov_insts_area(nb) + nb.total_filler_area) as f32 / nb.white_space_area as f32;
                self.set_target_density(b, density);
                let nb = &mut self.nbs[b];
                nb.movable_area = (nb.target_density * nb.white_space_area as f32) as i64;
            }
            let nb = &self.nbs[b];
            let microns = dbu_area(d, delta_area as f64) as f32;
            let base = if retained_inflation { previous_area } else { nesterov_insts_area(nb) };
            let pct = (delta_area as f32 / base as f32) * 100.0f32;
            log.info("GPL", 107, format!("Timing-driven: repair_design delta area: {microns:.3} um^2 ({pct:+.2}%)"));
            let gpct = if nbc_before > 0 { (nbc_delta as f32 / nbc_before as f32) * 100.0f32 } else { 0.0 };
            log.info("GPL", 108, format!("Timing-driven: repair_design, gpl delta gcells: {nbc_delta} ({gpct:+.2}%)"));
            log.info("GPL", 109, format!("Timing-driven: repair_design, gcells created: {created}, deleted: {}", absorbed.deleted));
            log.info("GPL", 110, format!("Timing-driven: new target density: {}", crate::timing_driven::fmt_float(nb.target_density)));
            if !retained_inflation {
                delta_area = 0;
                created = 0;
                self.update_areas(b);
                update_density_size(&mut self.gcells, &self.nbs[b]);
            }
            // #12068 (in the f11b4276 pin): the repaired netlist starts the divergence tests over,
            // its HPWL the previous one
            let hpwl = self.hpwl();
            self.nbs[b].reset_min_sum_overflow();
            self.nbs[b].prev_hpwl = hpwl;
        }
        self.refresh_cur_gradients();
        let hpwl = self.hpwl();
        (self.min_hpwl, self.is_min_hpwl) = td_min_hpwl(self.average_overflow_unscaled, hpwl);
        if self.is_min_hpwl {
            self.min_hpwl_overflow = self.average_overflow_unscaled;
            self.min_hpwl_iter = iter + 1;
        }
        // the next iteration restarts the momentum (GPL-0111, upstream af3dfe97f09)
        self.reset_nesterov_momentum = true;
        if !proceed {
            td.state.enabled = false;
        }
        Ok(())
    }
}

/// `updateDensitySize` for one cell.
fn update_density_size_one(g: &mut GCell, nb: &Nb) {
    let (bsx, bsy) = (nb.bg.size_x, nb.bg.size_y);
    let thr_x = ld::SQRT2.times(Ld::from_f64(bsx));
    let thr_y = ld::SQRT2.times(Ld::from_f64(bsy));
    let size_x = ld::SQRT2.times(Ld::from_f32(bsx as f32)).to_f32();
    let size_y = ld::SQRT2.times(Ld::from_f32(bsy as f32)).to_f32();
    let (dx, dy) = (g.dx(), g.dy());
    let (scale_x, dsx) = if Ld::from_u64(dx as u64) < thr_x { (dx as f32 / thr_x.to_f32(), size_x) } else { (1.0, dx as f32) };
    let (scale_y, dsy) = if Ld::from_u64(dy as u64) < thr_y { (dy as f32 / thr_y.to_f32(), size_y) } else { (1.0, dy as f32) };
    g.set_density_size(dsx as i32, dsy as i32);
    g.density_scale = scale_x * scale_y;
}

/// `GCell::setSize`: the box resized about its own (integer) centre — halves truncated, so an odd
/// size loses one. The density box is left to `updateDensitySize`.
fn set_size(g: &mut GCell, dx: i32, dy: i32) {
    let (cx, cy) = ((g.lx + g.ux) / 2, (g.ly + g.uy) / 2);
    g.lx = cx - dx / 2;
    g.ly = cy - dy / 2;
    g.ux = cx + dx / 2;
    g.uy = cy + dy / 2;
}

/// `RouteBase::inflateCell` with an area limit (late inflation of a timing-driven pass's new
/// cells): the ratio bounded so the cell grows by at most `area_limit`, each side scaled by its
/// square root (in double) and rounded DOWN to an even size; nothing when the cell or the limit is
/// empty, the ratio is not finite or at most 1, or the even rounding would shrink a side, add
/// nothing or overrun the limit. Returns the area added. (Ordinary routability inflation rounds to
/// nearest and has no limit; that is the other arm, in `routability`.)
fn inflate_cell_limited(g: &mut GCell, ratio: f32, area_limit: i64) -> i64 {
    let (old_width, old_height) = (g.dx(), g.dy());
    let old_area = i64::from(old_width) * i64::from(old_height);
    if old_area <= 0 || area_limit <= 0 || !ratio.is_finite() || ratio <= 1.0 {
        return 0;
    }
    let bounded_ratio = f64::from(ratio).min(1.0 + area_limit as f64 / old_area as f64);
    let scale = bounded_ratio.sqrt();
    let width = 2 * ((f64::from(old_width) * scale / 2.0) as i32);
    let height = 2 * ((f64::from(old_height) * scale / 2.0) as i32);
    let delta = i64::from(width) * i64::from(height) - old_area;
    if width < old_width || height < old_height || delta <= 0 || delta > area_limit {
        return 0;
    }
    set_size(g, width, height);
    i64::from(g.dx()) * i64::from(g.dy()) - old_area
}

/// `percentDiff`: the relative change in percent, 0 from 0.
fn percent_diff(old: f64, new: f64) -> f64 {
    if old == 0.0 {
        0.0
    } else {
        (new - old) / old * 100.0
    }
}

impl Nesterov {
    fn is_std_instance(&self, gi: usize) -> bool {
        self.gcells[gi].is_instance() && !self.gcells[gi].macro_
    }

    /// `RouteBase`'s construction: one slot per region, the regions' instance area, and
    /// `resizeMinRcCellSize` (every cell 0 × 0).
    pub fn route_base_init(&mut self, rb: &mut RouteBase) {
        let area = self.nbs.iter().map(nesterov_insts_area).sum();
        rb.init(self.nbs.len(), area);
        self.min_rc_cell_size = vec![(0, 0); self.gcells.len()];
    }

    /// `GCell::getInflationArea`: a cell's area above its instances' own (the instance boxes carry
    /// the master, the padding and the pin-density extension; a cluster's is their bounding box),
    /// at least 0; a filler has none.
    fn gcell_inflation_area(&self, c: &Common, gi: usize) -> i64 {
        let g = &self.gcells[gi];
        let Some(first) = g.inst else { return 0 };
        let physical = if g.members.len() > 1 {
            let (mut lx, mut ly, mut ux, mut uy) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
            for &k in &g.members {
                let i = &c.insts[k];
                lx = lx.min(i.lx);
                ly = ly.min(i.ly);
                ux = ux.max(i.ux);
                uy = uy.max(i.uy);
            }
            i64::from(ux - lx) * i64::from(uy - ly)
        } else {
            i64::from(c.insts[first].dx()) * i64::from(c.insts[first].dy())
        };
        (i64::from(g.dx()) * i64::from(g.dy()) - physical).max(0)
    }

    /// `NesterovBase::getInflationArea`: the region's standard cells' inflation area, plus each
    /// macro's scaled by the target density (`std::round` of the float product).
    fn nb_inflation_area(&self, c: &Common, b: usize) -> i64 {
        let nb = &self.nbs[b];
        let mut area = 0i64;
        for &gi in &nb.cells {
            if self.is_std_instance(gi) {
                area += self.gcell_inflation_area(c, gi);
            } else if self.gcells[gi].is_instance() && self.gcells[gi].macro_ {
                area += (self.gcell_inflation_area(c, gi) as f32 * nb.target_density).round() as i64;
            }
        }
        area
    }

    /// `RouteBase::inflateNewCells` (timing-driven placement after routability has finished): the
    /// cells this pass's repair made, grown by their tile's congestion so the routability the run
    /// already bought is not given back by the buffers. RUDY measured anew; the budget is the
    /// routability total less the inflation still standing (live geometry, not the per-pass
    /// charges); per region, the room under the routability maximum density beside the standard
    /// cells and fillers, at most that budget and at most the fillers' area (never raise the
    /// repaired design's density). Each new single-instance standard cell, in the region's order,
    /// on an actionable tile with a finite inflation ratio above 1, is grown (`inflateCell` with
    /// the area limit); the area added is paid for by whole fillers, rounded up. Returns the total
    /// added (the caller skips the call without new cells or nets). The reference also skips a
    /// cell whose last size change was routability's; a cell this pass made has had no
    /// routability change yet, so that test never fires here.
    fn inflate_new_cells(&mut self, log: &mut Log, d: &Design, rb: &mut RouteBase, router: &mut dyn Router, c: &Common, new_cells: &[(usize, usize)]) -> Res<i64> {
        let (locations, centres) = (placed_locations(c, self), self.std_centres());
        rb.calculate_rudy_tiles(log, router, &locations, &centres)?;
        let mut total_added = 0i64;
        let mut live_inflation = 0i64;
        for b in 0..self.nbs.len() {
            live_inflation += self.nb_inflation_area(c, b);
        }
        let budget = (rb.original_movable_area as f64 * f64::from(rb.vars.max_inflation_total)) as i64;
        let mut remaining_budget = (budget - live_inflation).max(0);
        let is_new: std::collections::HashSet<usize> = new_cells.iter().map(|&(_, gi)| gi).collect();
        for b in 0..self.nbs.len() {
            // the cached areas are still the design before the repair: measured here
            let mut standard_cell_area = 0i64;
            for &gi in &self.nbs[b].cells {
                if self.is_std_instance(gi) {
                    standard_cell_area += i64::from(self.gcells[gi].dx()) * i64::from(self.gcells[gi].dy());
                }
            }
            let nb = &self.nbs[b];
            let available_area = nb.white_space_area - nb.macro_insts_area;
            let room = (f64::from(rb.vars.max_density) * available_area as f64) as i64 - standard_cell_area - nb.total_filler_area;
            let filler_area = i64::from(nb.filler_dx) * i64::from(nb.filler_dy);
            let removable_area = filler_area * nb.fillers as i64;
            let mut available = room.max(0).min(remaining_budget).min(removable_area);
            let mut added = 0i64;
            for k in 0..self.nbs[b].cells.len() {
                let gi = self.nbs[b].cells[k];
                if !self.is_std_instance(gi) || !self.gcells[gi].members.is_empty() || !is_new.contains(&gi) {
                    continue;
                }
                let Some((actionable, ratio)) = rb.inflation_ratio_at(self.gcells[gi].d_cx(), self.gcells[gi].d_cy()) else { continue };
                if !actionable || !ratio.is_finite() || ratio <= 1.0 || available == 0 {
                    continue;
                }
                let delta = inflate_cell_limited(&mut self.gcells[gi], ratio, available);
                available -= delta;
                added += delta;
            }
            if added > 0 {
                let fillers = (added + filler_area - 1) / filler_area;
                self.cut_filler_cells(log, d, b, fillers * filler_area);
            }
            remaining_budget -= added;
            total_added += added;
            let group = self.nbs[b].group.as_ref().map(|g| format!(" in group {g}")).unwrap_or_default();
            log.debug("GPL", "timing", 1, || format!("Timing-driven: new-cell congestion inflation: {:.3} um^2{group}.", dbu_area(d, added as f64)));
        }
        Ok(total_added)
    }

    /// `NesterovBase::updateTimingDrivenDensity` (a timing-driven pass that kept routability's
    /// inflation): the areas measured, the target density solved from `D * whitespace = std +
    /// fillers + D * macros` (the float division of the reference), the movable area the region's
    /// instances plus fillers, the density sizes. With no space beside the macros the density
    /// stands, unless cells or fillers still need room (GPL-0334).
    fn update_timing_driven_density(&mut self, log: &mut Log, d: &Design, b: usize) -> Res<()> {
        self.update_areas(b);
        let nb = &self.nbs[b];
        let available_area = nb.white_space_area - nb.macro_insts_area;
        if available_area <= 0 {
            if available_area < 0 || nb.std_insts_area != 0 || nb.total_filler_area != 0 {
                let region = nb.group.clone().unwrap_or_else(|| "top-level".to_string());
                return log.error("GPL", 334, format!("Cannot update timing-driven density in region '{region}': non-macro available area is {:.3} um^2, standard-cell area is {:.3} um^2, and filler area is {:.3} um^2.", dbu_area(d, available_area as f64), dbu_area(d, nb.std_insts_area as f64), dbu_area(d, nb.total_filler_area as f64)));
            }
        } else {
            let density = (nb.std_insts_area + nb.total_filler_area) as f32 / available_area as f32;
            self.set_target_density(b, density);
        }
        let nb = &mut self.nbs[b];
        nb.movable_area = nesterov_insts_area(nb) + nb.total_filler_area;
        update_density_size(&mut self.gcells, &self.nbs[b]);
        Ok(())
    }

    /// `updateMinRcCellSize`: each standard instance cell's size now.
    fn update_min_rc_cell_size(&mut self) {
        for gi in 0..self.gcells.len() {
            if self.is_std_instance(gi) {
                self.min_rc_cell_size[gi] = (self.gcells[gi].dx(), self.gcells[gi].dy());
            }
        }
    }

    /// `NesterovBase::setTargetDensity`: the region's and every bin's, then the bins' fixed area
    /// again (it is scaled by it).
    fn set_target_density(&mut self, b: usize, density: f32) {
        let nb = &mut self.nbs[b];
        nb.target_density = density;
        for bin in nb.bg.bins.iter_mut() {
            bin.target_density = density;
        }
        update_bins_non_place_area(nb);
    }

    /// `updateAreas`: the region's standard and macro instance areas from its cells' sizes now.
    fn update_areas(&mut self, b: usize) {
        let (mut std, mut mac) = (0i64, 0i64);
        for &gi in &self.nbs[b].cells {
            let g = &self.gcells[gi];
            if !g.is_instance() {
                continue;
            }
            let a = i64::from(g.dx()) * i64::from(g.dy());
            if g.macro_ {
                mac += a;
            } else {
                std += a;
            }
        }
        self.nbs[b].std_insts_area = std;
        self.nbs[b].macro_insts_area = mac;
    }

    /// `cutFillerCells`: fillers taken out from the back of the region's cells — as many whole
    /// fillers as the inflation covers — each with its state kept; the filler area left; and when
    /// more than a filler's area is still to be absorbed, the target density raised to take it.
    fn cut_filler_cells(&mut self, log: &mut Log, d: &Design, b: usize, inflation_area: i64) {
        if inflation_area < 0 {
            log.warn("GPL", 313, format!("Negative area provided to remove fillers: {}. Expected positive value, ignoring.", dbu_area(d, inflation_area as f64)));
            return;
        }
        let single = i64::from(self.nbs[b].filler_dx) * i64::from(self.nbs[b].filler_dy);
        let max_remove = (inflation_area / single).min(self.nbs[b].fillers as i64);
        let (area_before, count_before) = (self.nbs[b].total_filler_area, self.nbs[b].fillers);
        let mut available = single * self.nbs[b].fillers as i64;
        let mut removed = 0i64;
        let mut i = self.nbs[b].cells.len() as i64 - 1;
        while i >= 0 && removed < max_remove {
            let gi = self.nbs[b].cells[i as usize];
            if self.gcells[gi].is_filler() {
                let f = self.nbs[b].swap_pop(i as usize);
                let nb = &mut self.nbs[b];
                nb.removed_fillers.push(f);
                nb.fillers -= 1;
                available -= single;
                removed += 1;
            }
            i -= 1;
        }
        self.nbs[b].total_filler_area = available;
        let nb = &self.nbs[b];
        if single * nb.fillers as i64 != nb.total_filler_area {
            log.warn("GPL", 312, format!("Unexpected filler area! The value {}, should be equal to totalFillerArea_ {}.", dbu_area(d, (single * nb.fillers as i64) as f64), dbu_area(d, nb.total_filler_area as f64)));
        }
        let count_pct = if count_before != 0 { (nb.fillers as i64 - count_before as i64) as f64 / count_before as f64 * 100.0 } else { 0.0 };
        log.debug("GPL", "routability", 1, || format!("Removing fillers, count: Before: {}, After: {} ({:+.2}%)", count_before, nb.fillers, count_pct));
        let area_pct = if area_before != 0 { (nb.total_filler_area - area_before) as f64 / area_before as f64 * 100.0 } else { 0.0 };
        log.debug("GPL", "routability", 1, || format!("Filler area (um^2)     : Before: {:.3}, After: {:.3} ({:+.2}%)", dbu_area(d, area_before as f64), dbu_area(d, nb.total_filler_area as f64), area_pct));
        let removed_area = single * removed;
        let remaining = inflation_area - removed_area;
        log.debug("GPL", "routability", 1, || format!("Removed fillers count: {}, area removed: {:.3} um^2. Remaining area to be compensated by modifying density: {:.3} um^2", removed, dbu_area(d, removed_area as f64), dbu_area(d, remaining as f64)));
        if remaining > single {
            let total = nesterov_insts_area(nb) + removed_area + nb.total_filler_area + remaining;
            let density = total as f32 / nb.white_space_area as f32;
            self.set_target_density(b, density);
            let nb = &mut self.nbs[b];
            nb.movable_area = (nb.white_space_area as f32 * nb.target_density) as i64;
            log.debug("GPL", "routability", 1, || format!("New target density: {}", nb.target_density));
        }
    }

    /// `restoreRemovedFillers`: every filler taken out since the last minimum put back at the
    /// end, in the order it was taken (GPL-0080..0082).
    fn restore_removed_fillers(&mut self, log: &mut Log, d: &Design, b: usize) {
        let n = self.nbs[b].removed_fillers.len();
        log.debug("GPL", "routability", 1, || format!("Restoring {n} previously removed fillers."));
        if n == 0 {
            return;
        }
        let nb = &mut self.nbs[b];
        let (count_before, area_before) = (nb.fillers, nb.total_filler_area);
        let single = i64::from(nb.filler_dx) * i64::from(nb.filler_dy);
        let removed = std::mem::take(&mut nb.removed_fillers);
        for f in &removed {
            nb.push_back(f);
            nb.fillers += 1;
            nb.total_filler_area += single;
        }
        let count_pct = if count_before > 0 { (nb.fillers - count_before) as f64 / count_before as f64 * 100.0 } else { 0.0 };
        let area_pct = if area_before > 0 { (nb.total_filler_area - area_before) as f64 / area_before as f64 * 100.0 } else { 0.0 };
        log.debug("GPL", "routability", 1, || format!("Number of fillers before restoration {} and after {} . Relative change: {:+.2}%%", count_before, nb.fillers, count_pct));
        log.debug("GPL", "routability", 1, || format!("Total filler area before restoration {:.2} and after {:.2} (um^2). Relative change: {:+.2}%%", dbu_area(d, area_before as f64), dbu_area(d, nb.total_filler_area as f64), area_pct));
    }

    /// `revertToMinCongestion`: every standard cell back to its size at the minimum congestion,
    /// each region to that pass's target density with its removed fillers restored; the
    /// accumulated inflation as it stood then (GPL-0055..0057).
    fn revert_to_min_congestion(&mut self, log: &mut Log, d: &Design, rb: &mut RouteBase, common: &Common) {
        // before the first pass there is no minimum on record (upstream 4cdc53a902b)
        if rb.revert_count < 1 {
            return;
        }
        let first = rb.min_rc_target_density.first().copied().unwrap_or(0.0);
        log.info("GPL", 55, format!("Reverting inflation and target density to the pass with the minimum observed routing congestion ({:.4}), target density {:.4}.", rb.min_rc, first));
        for gi in 0..self.gcells.len() {
            if self.is_std_instance(gi) {
                let (dx, dy) = self.min_rc_cell_size[gi];
                set_size(&mut self.gcells[gi], dx, dy);
            }
        }
        for b in 0..self.nbs.len() {
            let group = self.nbs[b].group.as_ref().map(|g| format!(" ({g})")).unwrap_or_default();
            let td = rb.min_rc_target_density[b];
            log.debug("GPL", "routability", 1, || format!("Target density at minimum routing congestion: {td:.4}{group}"));
            self.set_target_density(b, rb.min_rc_target_density[b]);
            self.restore_removed_fillers(log, d, b);
            update_density_size(&mut self.gcells, &self.nbs[b]);
            rb.accumulated[b] = rb.min_rc_inflated[b];
        }
        rb.net_weights = rb.min_rc_net_weights.clone();
        self.apply_net_weights(common, rb);
        rb.reset_resources();
    }

    /// `applyNetWeights`: each net's weight from the route base's map (at least 1), every other
    /// net back to 1; how many are above 1.
    fn apply_net_weights(&mut self, common: &Common, rb: &RouteBase) -> usize {
        let mut weighted = 0;
        for (n, g) in self.gnets.iter_mut().enumerate() {
            let mut w = 1.0f32;
            if let Some(&x) = rb.net_weights.get(&common.nets[n].0) {
                w = w.max(x);
            }
            g.custom_weight = w;
            if w > 1.0 {
                weighted += 1;
            }
        }
        weighted
    }

    /// `scaleInflationToBudget`: the area this pass would add (each inflated standard cell's area
    /// times its tile's excess ratio) against its ration — a sixth of the budget, or what is left
    /// of it; over the ration every tile's excess is scaled down (GPL-0099). Whether the budget is
    /// spent.
    fn scale_inflation_to_budget(&self, log: &mut Log, rb: &mut RouteBase) -> bool {
        if rb.original_movable_area <= 0 {
            return false;
        }
        let budget = crate::route_base::inflation_budget(rb.original_movable_area, rb.vars.max_inflation_total);
        let spent = rb.total_inflation() as f64;
        let allowed = (budget / 6.0).min(budget - spent);
        let mut wanted = 0.0f64;
        for nb in &self.nbs {
            for &gi in &nb.cells {
                if !self.is_std_instance(gi) {
                    continue;
                }
                let g = &self.gcells[gi];
                let Some(ratio) = rb.inflated_ratio_at(g.d_cx(), g.d_cy()) else { continue };
                if f64::from(ratio) <= 1.0 {
                    continue;
                }
                let area = f64::from(g.dx()) * f64::from(g.dy());
                wanted += area * (f64::from(ratio) - 1.0);
            }
        }
        if wanted <= 0.0 || wanted <= allowed {
            return spent + wanted >= budget;
        }
        let scale = 0.0f64.max(allowed / wanted);
        rb.scale_inflated(scale);
        let (unspent, total) = (100.0 * (budget - spent - allowed) / rb.original_movable_area as f64, 100.0 * f64::from(rb.vars.max_inflation_total));
        log.debug("GPL", "routability", 1, || format!("Routability inflation trimmed to {:.2}% of what this iteration asked for; {:.2}% of the {:.2}% budget still unspent.", 100.0 * scale, unspent, total));
        spent + allowed >= budget
    }

    /// `RouteBase::routability`: congestion measured; below the target routability ends. Else
    /// the minimum kept (GPL-0048) or a non-improvement counted (GPL-0049); the tiles' inflated
    /// ratios set and trimmed to the budget; each region's standard cells in inflated tiles grown
    /// by the root of the ratio (GPL-0086, 0052), fillers cut for the area; then the exits — the
    /// target density over its maximum (GPL-0053), too many passes (GPL-0091), no improvement for
    /// three (GPL-0054), each reverting to the minimum — else the areas and density sizes renewed
    /// (GPL-0058..0063) and, with the budget spent (GPL-0097), the revert. Returns
    /// `(is_routability_need, is_revert_init_needed)`.
    fn routability(&mut self, log: &mut Log, d: &Design, r: &mut Routability<'_>, revert_count: i32) -> Res<(bool, bool)> {
        let (locations, centres) = (placed_locations(r.common, self), self.std_centres());
        let cur_rc = r.rb.measure(log, &mut *r.router, &locations, &centres)?;
        let v = r.rb.vars;
        if cur_rc < v.target_rc {
            log.info("GPL", 50, format!("Weighted routing congestion is lower than target routing congestion({:.4}), end routability optimization.", v.target_rc));
            r.rb.reset_resources();
            return Ok((false, false));
        }
        if (r.rb.min_rc - cur_rc) > r.rb.min_rc * 0.005f32 {
            log.info("GPL", 48, format!("Congestion improved on previous minimum ({}); updating minimum.", fmt_g_prec(f64::from(r.rb.min_rc), 4)));
            r.rb.min_rc = cur_rc;
            r.rb.min_rc_violated = 0;
            for b in 0..self.nbs.len() {
                r.rb.min_rc_target_density[b] = self.nbs[b].target_density;
                self.nbs[b].removed_fillers.clear();
            }
            self.update_min_rc_cell_size();
            r.rb.min_rc_inflated = r.rb.accumulated.clone();
            r.rb.min_rc_net_weights = r.rb.net_weights.clone();
        } else {
            r.rb.min_rc_violated += 1;
            log.info("GPL", 49, format!("No improvement on minimum ({:.4}); consecutive non-improvement count: {}.", r.rb.min_rc, r.rb.min_rc_violated));
        }
        r.rb.set_inflated_ratios();
        let budget_spent = self.scale_inflation_to_budget(log, &mut r.rb);
        let n = self.nbs.len();
        let (mut prev_white, mut prev_movable, mut prev_filler, mut prev_total, mut prev_expected) = (vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n], vec![0f64; n]);
        for b in 0..n {
            r.rb.inflated_delta[b] = 0;
            for k in 0..self.nbs[b].cells.len() {
                let gi = self.nbs[b].cells[k];
                if !self.is_std_instance(gi) {
                    continue;
                }
                let g = &self.gcells[gi];
                let Some(ratio) = r.rb.inflated_ratio_at(g.d_cx(), g.d_cy()) else { continue };
                if f64::from(ratio) <= 1.0 {
                    continue;
                }
                let prev = i64::from(g.dx()) * i64::from(g.dy());
                let root = ratio.sqrt();
                let (nx, ny) = ((g.dx() as f32 * root).round() as i32, (g.dy() as f32 * root).round() as i32);
                set_size(&mut self.gcells[gi], nx, ny);
                let g = &self.gcells[gi];
                r.rb.inflated_delta[b] += i64::from(g.dx()) * i64::from(g.dy()) - prev;
            }
            r.rb.accumulated[b] += r.rb.inflated_delta[b];
            let delta = r.rb.inflated_delta[b];
            let nb = &self.nbs[b];
            let pct = (delta as f32 / nesterov_insts_area(nb) as f32) * 100.0f32;
            let delta_um2 = dbu_area(d, delta as f64) as f32;
            prev_white[b] = nb.white_space_area as f64;
            prev_movable[b] = nb.movable_area as f64;
            prev_filler[b] = nb.total_filler_area as f64;
            prev_total[b] = (nesterov_insts_area(nb) + nb.total_filler_area) as f64;
            prev_expected[b] = delta as f64 + prev_total[b];
            self.cut_filler_cells(log, d, b, delta);
            {
                let nb = &self.nbs[b];
                let spent = if r.rb.original_movable_area > 0 { 100.0 * r.rb.total_inflation() as f64 / r.rb.original_movable_area as f64 } else { 0.0 };
                let group = nb.group.as_ref().map(|g| format!(" in group {g}")).unwrap_or_default();
                log.info("GPL", 86, format!("Inflation {:+.3} um^2 ({:+.2}% of movable), {:.2}% of the {:.2}% budget spent; target density {:.4}{}.", delta_um2, pct, spent, 100.0 * f64::from(v.max_inflation_total), nb.target_density, group));
            }
            if self.nbs[b].target_density > v.max_density {
                let nb = &self.nbs[b];
                let group = nb.group.as_ref().map(|g| format!(" in group {g}")).unwrap_or_default();
                log.info("GPL", 53, format!("Target density {:.4} exceeds the maximum allowed {:.4}{}.", nb.target_density, v.max_density, group));
                self.revert_to_min_congestion(log, d, &mut r.rb, r.common);
                return Ok((false, true));
            }
        }
        if revert_count >= 50 {
            log.info("GPL", 91, format!("Routability mode reached the maximum allowed reverts {revert_count}"));
            self.revert_to_min_congestion(log, d, &mut r.rb, r.common);
            return Ok((false, true));
        }
        if r.rb.min_rc_violated >= 3 {
            log.info("GPL", 54, format!("No improvement in routing congestion for {} consecutive iterations (limit is {}).", r.rb.min_rc_violated, 3));
            self.revert_to_min_congestion(log, d, &mut r.rb, r.common);
            return Ok((false, true));
        }
        for b in 0..n {
            self.update_areas(b);
            let nb = &self.nbs[b];
            let new_total = (nesterov_insts_area(nb) + nb.total_filler_area) as f64;
            let new_expected = r.rb.inflated_delta[b] as f64 + new_total;
            log.debug("GPL", "routability", 1, || format!("White space area:           {:10.3} um^2 ({:+.2}%)", dbu_area(d, nb.white_space_area as f64), percent_diff(prev_white[b], nb.white_space_area as f64)));
            log.debug("GPL", "routability", 1, || format!("Movable instances area:     {:10.3} um^2 ({:+.2}%)", dbu_area(d, nb.movable_area as f64), percent_diff(prev_movable[b], nb.movable_area as f64)));
            log.debug("GPL", "routability", 1, || format!("Total filler area:          {:10.3} um^2 ({:+.2}%)", dbu_area(d, nb.total_filler_area as f64), percent_diff(prev_filler[b], nb.total_filler_area as f64)));
            log.debug("GPL", "routability", 1, || format!("Total non-inflated area:    {:10.3} um^2 ({:+.2}%)", dbu_area(d, new_total), percent_diff(prev_total[b], new_total)));
            log.debug("GPL", "routability", 1, || format!("Total inflated area:        {:10.3} um^2 ({:+.2}%)", dbu_area(d, new_expected), percent_diff(prev_expected[b], new_expected)));
            log.debug("GPL", "routability", 1, || format!("New Target Density:         {:10.4}", nb.target_density));
            update_density_size(&mut self.gcells, &self.nbs[b]);
        }
        // `weightCongestedNets`
        if let Some(depositors) = r.rb.weight_congested_nets(&mut *r.router)? {
            let weighted = self.apply_net_weights(r.common, &r.rb);
            log.info("GPL", 93, format!("Weighted {weighted} of {depositors} nets feeding congested tiles, up to {:.2}x wirelength weight.", r.rb.vars.net_weight_max));
        } else {
            self.apply_net_weights(r.common, &r.rb);
        }
        r.rb.reset_resources();
        if budget_spent {
            log.info("GPL", 97, format!("Total routability inflation {:.2}% of the movable area spent the {:.2}% budget, ending routability.", 100.0 * r.rb.total_inflation() as f64 / r.rb.original_movable_area as f64, 100.0 * f64::from(r.rb.vars.max_inflation_total)));
            self.revert_to_min_congestion(log, d, &mut r.rb, r.common);
        }
        Ok((!budget_spent, true))
    }
}

/// See [`Nesterov::wire_length_preconditioner`].
fn wl_preconditioner(pins: &[usize], gnets: &[GNet], pin_net: &[usize]) -> f32 {
    let mut pre = 0.0f32;
    for &p in pins {
        pre += gnets[pin_net[p]].total_weight();
    }
    pre
}

/// A cell's pins as `spreadStackedGCells` keys them: (net, offset x, offset y) for each pin on a
/// net of more than one pin (`(net, pins on the net, offset x, offset y)` in), sorted.
fn stack_pins(pins: impl Iterator<Item = (usize, usize, i32, i32)>) -> Vec<(usize, i32, i32)> {
    let mut out: Vec<(usize, i32, i32)> = pins.filter(|&(_, n, _, _)| n > 1).map(|(net, _, x, y)| (net, x, y)).collect();
    out.sort_unstable();
    out
}

/// The slot centres `spreadStackedGCells` gives a stack of `count` cells centred at `center`,
/// each of density size `dd`, in the region `bg` (lx, ly, ux, uy), in the stack's order.
fn stack_slots(count: usize, center: (i32, i32), dd: (i32, i32), bg: (i32, i32, i32, i32)) -> Vec<(i32, i32)> {
    let count = count as i32;
    let cols = f64::from(count).sqrt().ceil() as i32;
    let rows = (count + cols - 1) / cols;
    let (region_dx, region_dy) = (bg.2 - bg.0, bg.3 - bg.1);
    let pitch_x = dd.0.min(region_dx / cols).max(1);
    let pitch_y = dd.1.min(region_dy / rows).max(1);
    let (grid_dx, grid_dy) = (cols * pitch_x, rows * pitch_y);
    // a region narrower than one DBU per slot: the grid starts at its low edge
    let grid_lx = (center.0 - grid_dx / 2).clamp(bg.0, bg.0.max(bg.2 - grid_dx));
    let grid_ly = (center.1 - grid_dy / 2).clamp(bg.1, bg.1.max(bg.3 - grid_dy));
    (0..count).map(|k| (grid_lx + (k % cols) * pitch_x + pitch_x / 2, grid_ly + (k / cols) * pitch_y + pitch_y / 2)).collect()
}

/// Where Nesterov placement put each placed instance: (design instance, lower-left), as
/// `updateDbGCells` writes it — `dbLocationAt` the density centre: the centre plus the offset
/// recorded at read (OpenROAD #12415; before, the centre less half the padded, scaled instance,
/// plus the left padding).
pub fn placed_locations(c: &Common, nb: &Nesterov) -> Vec<(usize, i32, i32)> {
    let mut out = Vec::new();
    for g in nb.gcells.iter().filter(|g| g.inst.is_some()) {
        // every instance of a cluster at the cluster's centre
        let members = if g.members.is_empty() { vec![g.inst.expect("an instance cell")] } else { g.members.clone() };
        for k in members {
            let i = &c.insts[k];
            let (lx, ly) = i.db_location_at(g.d_cx(), g.d_cy());
            out.push((i.db.expect("a placed instance is a design instance"), lx, ly));
        }
    }
    out
}

/// `Replace::doNesterovPlace` from GPL-0084 (the placer is built): the reference HPWL, the
/// placer's init, then the loop — `NesterovPlace::doNesterovPlace` — and its report. Returns the
/// final iteration.
pub fn do_nesterov_place(log: &mut Log, d: &Design, np: &mut Nesterov, route: Option<&mut Routability<'_>>, td: Option<&mut TimingDriven<'_>>) -> Res<i32> {
    // `NesterovPlaceVars`: the reference HPWL, from the design's own (initial) HPWL when unset.
    init_nesterov_loop(log, np)?;
    resume_nesterov_place(log, d, np, 0, route, td)
}

/// What `initNesterovPlace` does to a new placer before its loop: the reference HPWL, from the
/// design's own (initial) HPWL when unset (`NesterovPlaceVars`), then `NesterovPlace::init`.
pub fn init_nesterov_loop(log: &mut Log, np: &mut Nesterov) -> Res<()> {
    let design_hpwl = np.hpwl();
    np.reference_hpwl = derived_reference_hpwl(np.o.reference_hpwl, design_hpwl);
    np.np_init(log)
}

/// `Replace::doNesterovPlace` on a placer `initNesterovPlace` already built and initialised: the
/// loop from iteration 0.
pub fn run_nesterov_loop(log: &mut Log, d: &Design, np: &mut Nesterov) -> Res<i32> {
    resume_nesterov_place(log, d, np, 0, None, None)
}

impl Nesterov {
    /// `NesterovBase::redistributeFillerCells` for region `b` (incremental placement, before its
    /// first pass): each bin's free capacity (its target share of the area less its placed and
    /// fixed area, at least 0), summed in bin order; GPL-0332 and nothing moved when that is not
    /// positive or short of the fillers' area. Otherwise every bin gets a whole number of fillers
    /// in proportion (largest remainder: the leftover goes to the bins libc++'s `partial_sort`
    /// puts first by remainder), and the fillers, in the region's order, fill the bins in order —
    /// each at its bin's centre jittered by up to half the bin less half the cell (a boost
    /// `uniform_int` draw from the region's generator per axis, only when that range is
    /// positive), every coordinate set there and its gradients zeroed. Then the density centres,
    /// the field, and GPL-0333.
    pub fn redistribute_filler_cells(&mut self, log: &mut Log, b: usize) {
        if self.nbs[b].fillers == 0 {
            return;
        }
        let nb = &self.nbs[b];
        let bins = &nb.bg.bins;
        let mut free_capacity = vec![0.0f64; bins.len()];
        let mut total_free_capacity = 0.0f64;
        for (k, bin) in bins.iter().enumerate() {
            let scaled_bin_area = bin.area() as f64 * f64::from(bin.target_density);
            let free = scaled_bin_area - bin.inst_placed as f64 - bin.non_place as f64;
            free_capacity[k] = free.max(0.0);
            total_free_capacity += free_capacity[k];
        }
        let num_fillers = nb.fillers;
        let dbu2 = f64::from(nb.dbu) * f64::from(nb.dbu);
        let free_capacity_um2 = (total_free_capacity as i64) as f64 / dbu2;
        let filler_area_um2 = nb.total_filler_area as f64 / dbu2;
        if total_free_capacity <= 0.0 || total_free_capacity < nb.total_filler_area as f64 {
            log.warn("GPL", 332, format!("Not enough free bin capacity ({free_capacity_um2:.3} um^2) to redistribute {num_fillers} filler cells ({filler_area_um2:.3} um^2); leaving filler positions unchanged."));
            return;
        }
        let mut quota = vec![0usize; bins.len()];
        let mut remainder = vec![0.0f64; bins.len()];
        let mut assigned = 0usize;
        for k in 0..bins.len() {
            let exact = free_capacity[k] / total_free_capacity * num_fillers as f64;
            quota[k] = exact as usize;
            remainder[k] = exact - quota[k] as f64;
            assigned += quota[k];
        }
        let assigned = assigned.min(num_fillers);
        let leftover = num_fillers - assigned;
        if leftover > 0 {
            let mut order: Vec<usize> = (0..bins.len()).collect();
            crate::order::libcxx_partial_sort_by(&mut order, leftover, |&x, &y| remainder[x] > remainder[y]);
            for &k in &order[..leftover] {
                quota[k] += 1;
            }
        }
        let n_bins = bins.len();
        let mut bin_idx = 0usize;
        let mut remaining_in_bin = quota[0];
        let mut repositioned = 0usize;
        for i in 0..self.nbs[b].cells.len() {
            let gi = self.nbs[b].cells[i];
            if !self.gcells[gi].is_filler() {
                continue;
            }
            while remaining_in_bin == 0 && bin_idx + 1 < n_bins {
                bin_idx += 1;
                remaining_in_bin = quota[bin_idx];
            }
            if remaining_in_bin == 0 {
                break;
            }
            let nb = &mut self.nbs[b];
            let bin = &nb.bg.bins[bin_idx];
            let (bcx, bcy) = ((bin.ux + bin.lx) / 2, (bin.uy + bin.ly) / 2);
            let (bdx, bdy) = (bin.ux - bin.lx, bin.uy - bin.ly);
            let g = &mut self.gcells[gi];
            let half_dx = (g.ux - g.lx) / 2;
            let half_dy = (g.uy - g.ly) / 2;
            let range_x = (bdx / 2 - half_dx).max(0);
            let range_y = (bdy / 2 - half_dy).max(0);
            let jitter_x = if range_x > 0 { uniform_int(&mut nb.generator, -range_x, range_x) } else { 0 };
            let jitter_y = if range_y > 0 { uniform_int(&mut nb.generator, -range_y, range_y) } else { 0 };
            let (cx, cy) = (bcx + jitter_x, bcy + jitter_y);
            // `GCell::setCenterLocation`: the box only (a filler has no pins)
            g.lx = cx - half_dx;
            g.ly = cy - half_dy;
            g.ux = cx + half_dx;
            g.uy = cy + half_dy;
            let pos = FloatPoint { x: cx as f32, y: cy as f32 };
            nb.cur[i] = pos;
            nb.cur_slp[i] = pos;
            nb.prev_slp[i] = pos;
            nb.next[i] = pos;
            nb.next_slp[i] = pos;
            nb.snapshot[i] = pos;
            nb.snapshot_slp[i] = pos;
            nb.cur_slp_wl[i] = FloatPoint::default();
            nb.cur_slp_den[i] = FloatPoint::default();
            nb.cur_slp_sum[i] = FloatPoint::default();
            remaining_in_bin -= 1;
            repositioned += 1;
        }
        let cur = self.nbs[b].cur.clone();
        self.update_gcell_density_center_location(b, &cur, IoIterate::Cur);
        self.update_density_field_bin(b);
        log.info("GPL", 333, format!("Redistributed {repositioned} filler cells into free bin capacity ({free_capacity_um2:.3} um^2 available, {filler_area_um2:.3} um^2 needed)."));
    }
}

/// `Replace::doNesterovPlace` again on the placer that already exists (`initNesterovPlace` finds
/// it: no new placer, no init — only the target overflow and the iteration limit are set anew),
/// the loop from `start_iter`. Incremental placement's second pass.
pub fn continue_nesterov_place(log: &mut Log, d: &Design, np: &mut Nesterov, overflow: f32, max_iter: i32, start_iter: i32) -> Res<i32> {
    np.o.overflow = overflow;
    np.max_iter = max_iter;
    resume_nesterov_place(log, d, np, start_iter, None, None)
}

/// The density-penalty guard's state across one loop: the factor, the best overflow seen, the
/// escalations so far.
struct PenaltyGuard {
    factor: f32,
    best_overflow: f32,
    retries: i32,
}

impl Nesterov {
    /// `enableIncrementalDensityPenaltyGuard`: the next loop runs the guard.
    pub fn enable_incremental_density_penalty_guard(&mut self) {
        self.incremental_penalty_guard_requested = true;
    }

    /// `applyDensityPenaltyFactor`: every region's penalty from its gradient-sum ratio
    /// (`updateDensityPenaltyFromRatio`), times `factor`; `factor` alone when the density sum is 0.
    fn apply_density_penalty_factor(&mut self, factor: f32) {
        for nb in self.nbs.iter_mut() {
            nb.density_penalty = if nb.density_grad_sum != 0.0 { (nb.wl_grad_sum / nb.density_grad_sum) * factor } else { factor };
        }
    }

    /// `guardIncrementalDensityPenalty`, once per iteration: an overflow below the best by more
    /// than 0.005 is the new best; one above it by more than 0.005 doubles the factor and applies
    /// it (GPL-0193), at most 10 times.
    fn guard_incremental_density_penalty(&mut self, log: &mut Log, g: &mut PenaltyGuard) {
        const OVERFLOW_TOLERANCE: f32 = 0.005;
        const GROWTH_RATIO: f32 = 2.0;
        const MAX_RETRIES: i32 = 10;
        let ov = self.average_overflow_unscaled;
        if ov < g.best_overflow - OVERFLOW_TOLERANCE {
            g.best_overflow = ov;
            return;
        }
        if ov <= g.best_overflow + OVERFLOW_TOLERANCE {
            return;
        }
        if g.retries >= MAX_RETRIES {
            return;
        }
        g.retries += 1;
        g.factor *= GROWTH_RATIO;
        self.apply_density_penalty_factor(g.factor);
        log.info("GPL", 193, format!("Incremental density-penalty guard: overflow regressed past {:.3}; escalating the penalty factor to {} in place (retry {}).", g.best_overflow, g.factor, g.retries));
    }

    /// `setAllowDivergenceRecovery`.
    pub fn set_allow_divergence_recovery(&mut self, allow: bool) {
        self.allow_divergence_recovery = allow;
    }

    /// `clearDivergence`: no region diverged, no message, every region's flag down.
    pub fn clear_divergence(&mut self) {
        self.num_region_diverged = 0;
        self.diverge = None;
        for nb in self.nbs.iter_mut() {
            nb.is_diverged = false;
        }
    }

}

/// `PlaceStop`: how a Nesterov loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceStop {
    NotRun,
    Converged,
    IterationLimit,
    RevertedAfterDivergence,
    Diverged,
}

impl Nesterov {
    /// `getFinalOverflow`: the last update's average unscaled overflow while it still describes
    /// the placement; after a revert (or before a loop's first update) the mean over the regions
    /// of their bins' unscaled overflow over the overflow denominator at the last update's
    /// iteration (`getCurrentSumOverflowUnscaled`).
    pub fn final_overflow(&self) -> f32 {
        if !self.overflow_update_is_stale {
            return self.average_overflow_unscaled;
        }
        let mut sum = 0.0f32;
        for nb in &self.nbs {
            sum += current_sum_overflow_unscaled(nb, self.last_overflow_iter, self.max_iter);
        }
        sum / self.nbs.len() as f32
    }
}

/// `getCurrentSumOverflowUnscaled(iter)`: the bins' unscaled overflow over `getOverflowDenominator`.
fn current_sum_overflow_unscaled(nb: &Nb, iter: i32, max_iter: i32) -> f32 {
    nb.bg.overflow_unscaled as f32 / overflow_denominator(nb, iter, max_iter)
}

/// `getOverflowDenominator`: the movable area, or 5% of the fixed area times the fraction of the
/// iterations done, the greater.
fn overflow_denominator(nb: &Nb, iter: i32, max_iter: i32) -> f32 {
    let fraction = iter as f32 / max_iter as f32;
    (nesterov_insts_area(nb) as f32).max(fraction * nb.non_place_insts_area as f32 * 0.05f32)
}

/// `PlacerBase::unlockAll` for every region: no cell (and no instance) locked.
pub fn unlock_all(np: &mut Nesterov, c: &mut Common) {
    for g in np.gcells.iter_mut().filter(|g| g.is_instance()) {
        g.locked = false;
    }
    for i in c.insts.iter_mut() {
        i.locked = false;
    }
}

/// Routability-driven placement's state across the loop: the route base, the router it measures
/// with, and the placer's instances (where each one is written).
pub struct Routability<'a> {
    pub rb: RouteBase,
    pub router: &'a mut dyn Router,
    /// Mutable: with timing-driven placement too, the resizer's new instances join it.
    pub common: &'a mut Common,
}

/// `NesterovPlace::DivergeAction`: what the loop does after the divergence test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DivergeAction {
    None,
    Resume,
    Stop,
}

/// `NesterovBase::kSettleFraction`.
const SETTLE_FRACTION: f32 = 0.6;

/// What one iteration does to routability's settle wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettleWait {
    Nothing,
    /// GPL-0099: the wait starts.
    Started,
    /// GPL-0103: the wait ends after this many extra iterations.
    Finished(i32),
}

/// The settle wait's step (`runRoutability`): the end reached but not settled, and no wait yet,
/// starts one at `iter`; settled with a wait running ends it; the new start (-1: none) and the
/// event.
fn settle_wait_step(start: i32, iter: i32, active: bool, settled: bool) -> (i32, SettleWait) {
    if active && !settled && start == -1 {
        (iter, SettleWait::Started)
    } else if settled && start != -1 {
        (-1, SettleWait::Finished(iter - start))
    } else {
        (start, SettleWait::Nothing)
    }
}

/// `kMaxDivergeReverts`, `kMaxRoutabilityDivergeAttempts`.
const MAX_DIVERGE_REVERTS: i32 = 3;
const MAX_ROUTABILITY_DIVERGE_ATTEMPTS: i32 = 2;

/// `tryRoutabilityDivergeRecovery`'s gate and count: none without the routability snapshot or
/// after 2 attempts, none once routability is off if the min-HPWL snapshot (which overwrote the
/// shared buffer) was saved or reverted to; else the attempt number, straight to the last when
/// routability is already off (a second attempt would replay the first).
fn routability_recovery_attempt(s: &LoopSnapshots, routability_need: bool) -> Option<i32> {
    if !s.route_saved || s.route_attempts >= MAX_ROUTABILITY_DIVERGE_ATTEMPTS {
        return None;
    }
    if !routability_need && (s.diverge_saved || s.diverge_reverts > 0) {
        return None;
    }
    Some(if routability_need { s.route_attempts + 1 } else { MAX_ROUTABILITY_DIVERGE_ATTEMPTS })
}

/// What `isDiverged` does after the routability recovery declined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DivergeFallback {
    /// GPL-0998: revert to the min-HPWL snapshot and go on.
    RevertAndResume,
    /// GPL-0997: revert to it once more and stop.
    RevertAndStop,
    /// GPL-0307 at the end.
    Error,
}

/// `isDiverged`'s fallback order: with reverts allowed, a saved min-HPWL snapshot and fewer than 3
/// reverts resumes; any earlier revert stops at the snapshot; otherwise (or reverts disabled) the
/// divergence is an error.
fn diverge_fallback(s: &LoopSnapshots, disable_revert: bool) -> DivergeFallback {
    if !disable_revert && s.diverge_saved && s.diverge_reverts < MAX_DIVERGE_REVERTS {
        DivergeFallback::RevertAndResume
    } else if !disable_revert && s.diverge_reverts > 0 {
        DivergeFallback::RevertAndStop
    } else {
        DivergeFallback::Error
    }
}

/// After the loop, the pin's rule (upstream e27117b72a, unchanged 4155ac31..a6e7f507): a loop that
/// ran out of iterations (unlike a divergence, which says nothing about the final placement) takes
/// the min-HPWL snapshot (GPL-0121) only when reverts are on, a snapshot was saved or reverted to,
/// its overflow is no worse than the current one, and its HPWL is strictly lower.
fn max_iter_takes_min_hpwl_snapshot(iter: i32, max_iter: i32, disable_revert: bool, s: &LoopSnapshots, snapshot_overflow: f32, overflow: f32, hpwl: i64) -> bool {
    iter >= max_iter && !disable_revert && (s.diverge_saved || s.diverge_reverts > 0) && snapshot_overflow <= overflow && s.diverge_hpwl < hpwl
}

/// The snapshot state `doNesterovPlace` resets at each call: the routability snapshot (saved,
/// WA coefficients, momentum, recovery attempts) and the min-HPWL one (saved, WA coefficients,
/// HPWL, reverts).
#[derive(Debug, Default)]
struct LoopSnapshots {
    route_saved: bool,
    route_coef: (f32, f32),
    route_a: f32,
    route_attempts: i32,
    diverge_saved: bool,
    diverge_coef: (f32, f32),
    diverge_hpwl: i64,
    diverge_reverts: i32,
}

/// `NesterovPlace::doNesterovPlace(start_iter)` with GPL-0084 before it.
fn resume_nesterov_place(log: &mut Log, d: &Design, np: &mut Nesterov, start_iter: i32, mut route: Option<&mut Routability<'_>>, mut td: Option<&mut TimingDriven<'_>>) -> Res<i32> {
    log.info("GPL", 84, "---- Execute Nesterov Global Placement.");
    // `Replace::doNesterovPlace`: in timing-driven mode, `Resizer::resizeSlackPreamble` next
    if let Some(t) = td.as_mut() {
        match route.as_mut() {
            Some(r) => r.router.resize_slack_preamble(log)?,
            None => t.router.as_deref_mut().expect("timing-driven placement alone holds its own router").resize_slack_preamble(log)?,
        }
    }
    // The overflow of the placement this call starts from — perhaps a snapshot an earlier call
    // reverted to; only the penalty guard reads it (#12297).
    let start_overflow = if np.incremental_penalty_guard_requested { np.final_overflow() } else { 0.0 };
    np.overflow_update_is_stale = true;
    np.last_overflow_iter = start_iter;
    // diverged in `init`: the loop is skipped
    if np.num_region_diverged > 0 {
        let (code, msg) = np.diverge.unwrap_or((0, ""));
        if np.allow_divergence_recovery {
            log.warn("GPL", code, msg);
            np.last_stop = PlaceStop::Diverged;
            return Ok(start_iter);
        }
        return log.error("GPL", code, msg);
    }
    // each call starts without an earlier call's snapshot or minimum HPWL (#12297)
    np.diverge_snapshot_overflow = 0.0;
    np.diverge_snapshot_iter = 0;
    np.min_hpwl = i64::MAX;
    np.min_hpwl_overflow = 0.0;
    np.min_hpwl_iter = 0;
    np.is_min_hpwl = false;
    // the density-penalty guard (incremental placement's second pass; not with routability)
    let guard_active = np.incremental_penalty_guard_requested && np.o.routability.is_none();
    np.incremental_penalty_guard_requested = false;
    let mut guard = PenaltyGuard { factor: 1.0, best_overflow: start_overflow, retries: 0 };
    if guard_active {
        np.apply_density_penalty_factor(guard.factor);
        log.info("GPL", 191, format!("Incremental density-penalty guard enabled: penalty factor {}, starting overflow {:.3}.", guard.factor, guard.best_overflow));
    }
    let mut original_area = 0i64;
    for nb in np.nbs.iter_mut() {
        nb.max_phi_coef_changed = false;
        nb.min_sum_overflow = 1e30;
        nb.hpwl_with_min_sum_overflow = 1e30;
        nb.is_converged = false;
        original_area += nesterov_insts_area(nb);
    }
    // the routability and min-HPWL snapshots, reset at each call
    let mut snaps = LoopSnapshots::default();
    let (mut route_iters, mut route_reverts) = (0i32, 0i32);
    // timing-driven: the reweights run, the area they added
    let (mut td_count, mut td_delta) = (0i32, 0i64);
    let mut cur_a = 1.0f32;
    let mut iter = start_iter;
    let mut stop = PlaceStop::IterationLimit;
    while iter < np.max_iter {
        if np.reset_nesterov_momentum {
            cur_a = 1.0;
            np.reset_nesterov_momentum = false;
            log.info("GPL", 111, "Timing-driven: restarting Nesterov momentum.");
        }
        let prev_a = cur_a;
        cur_a = ((1.0 + (4.0 * f64::from(prev_a) * f64::from(prev_a) + 1.0).sqrt()) * 0.5) as f32;
        let coeff = ((f64::from(prev_a) - 1.0) / f64::from(cur_a)) as f32;
        np.do_back_tracking(log, coeff);
        for b in 0..np.nbs.len() {
            np.nesterov_adjust_phi(b);
        }
        if np.num_region_diverged > 0 {
            stop = PlaceStop::Diverged;
            break;
        }
        np.np_update_next_iter(log, d, iter);
        for b in 0..np.nbs.len() {
            np.probe(log, b, "IT", iter, np.wl_coef_x, cur_a);
        }
        if guard_active {
            np.guard_incremental_density_penalty(log, &mut guard);
        }
        let routability = np.o.routability.is_some();
        // `is_routability_gpl_iter`: each such iteration extends the limit by one
        let routability_gpl_iter = is_routability_gpl_iter(snaps.route_saved, np.routability_need, np.average_overflow_unscaled, np.o.routability_end_overflow);
        if routability_gpl_iter {
            route_iters += 1;
            np.max_iter += 1;
        }
        // `runTimingDriven`, outside a routability iteration
        if let Some(t) = td.as_mut() {
            if !routability_gpl_iter || !routability {
                np.run_timing_driven(log, d, t, route.as_deref_mut(), iter, &mut td_count, &mut td_delta)?;
            }
        }
        match np.np_is_diverged(log, d, &mut snaps, &mut cur_a, route.as_deref_mut()) {
            // a stop that left no region diverged reverted to the snapshot first
            DivergeAction::Stop => {
                stop = if np.num_region_diverged > 0 { PlaceStop::Diverged } else { PlaceStop::RevertedAfterDivergence };
                break;
            }
            // the reverted placement goes on from the next iteration
            DivergeAction::Resume => {
                iter += 1;
                continue;
            }
            DivergeAction::None => {}
        }
        // `routabilitySnapshot`
        if routability && !snaps.route_saved && np.o.routability_snapshot_overflow >= np.average_overflow_unscaled {
            snaps.route_coef = (np.wl_coef_x, np.wl_coef_y);
            snaps.route_a = cur_a;
            snaps.route_saved = true;
            for b in 0..np.nbs.len() {
                np.save_snapshot(log, b);
            }
            log.info("GPL", 38, format!("Routability snapshot saved at iter = {}", iter + 1));
            let hpwl = np.hpwl();
            log.report(format!("{iter:9} | {:8.4} | {} | {:8} | {:9} | {:>5}", np.average_overflow_unscaled, fmt_e(hpwl as f64 / f64::from(d.dbu), 6, 13), " ", " ", " "));
        }
        // `runRoutability`
        if let Some(r) = route.as_mut() {
            let active = np.routability_need && np.average_overflow_unscaled <= np.o.routability_end_overflow;
            let settled = active && np.is_placement_settled();
            np.routability_settle_wait(log, iter, active, settled);
            if settled {
                np.nbs[0].reprint_header = true;
                route_reverts += 1;
                // `updateDbIoPins`: GRT and RUDY read the IO pins from the database
                let io = nb_io_pin_writes(&mut np.nbs[0], log);
                r.router.write_io_pins(log, &io)?;
                let (need, revert_init) = np.routability(log, d, r, route_reverts)?;
                np.routability_need = need;
                np.min_hpwl = i64::MAX;
                np.is_min_hpwl = false;
                if need || revert_init {
                    cur_a = snaps.route_a;
                    np.wl_coef_x = snaps.route_coef.0;
                    np.wl_coef_y = snaps.route_coef.1;
                    np.update_wirelength_force_wa();
                    for b in 0..np.nbs.len() {
                        np.revert_to_snapshot(log, b);
                        np.reset_min_sum_overflow(b);
                    }
                    np.overflow_update_is_stale = true;
                }
                if need && revert_init {
                    log.info("GPL", 87, "Routability end iteration: increase inflation and revert back to snapshot.");
                }
                if !need && revert_init {
                    log.info("GPL", 89, "Routability finished. Reverting to minimal observed routing congestion, could not reach target.");
                }
                if !need && !revert_init {
                    log.info("GPL", 90, "Routability finished. Target routing congestion achieved succesfully.");
                }
            }
        }
        if np.np_is_converged(log, d, iter, &mut route, route_iters)? {
            stop = PlaceStop::Converged;
            break;
        }
        iter += 1;
    }
    np.last_stop = stop;
    // a loop that ran out of iterations takes the min-HPWL snapshot when no worse (upstream e27117b72a)
    if max_iter_takes_min_hpwl_snapshot(iter, np.max_iter, np.o.disable_revert_if_diverge, &snaps, np.diverge_snapshot_overflow, np.average_overflow_unscaled, np.hpwl()) {
        log.warn("GPL", 121, "Reached the maximum number of iterations, reverting to snapshot with min hpwl.");
        np.revert_to_diverge_snapshot(log, &snaps);
    }
    // `reportResults`.
    if iter >= np.max_iter {
        log.warn("GPL", 1010, format!("GPL reached the maximum number of iterations for nesterov {}. Placement may have failed to converge.", np.max_iter));
    }
    let td_on = td.as_ref().is_some_and(|t| t.state.enabled);
    if route.is_some() || td_on {
        log.info("GPL", 1011, format!("Original area (um^2): {:.2}", dbu_area(d, original_area as f64)));
    }
    if let Some(r) = route.as_ref() {
        let inflation = r.rb.total_inflation();
        let pct = (100.0 * inflation as f64 / original_area as f64) as f32;
        log.info("GPL", 1012, format!("Total routability artificial inflation: {:.2} ({:+.2}%)", dbu_area(d, inflation as f64), pct));
    }
    if td_on {
        let pct = (100.0 * td_delta as f64 / original_area as f64) as f32;
        log.info("GPL", 1013, format!("Total timing-driven delta area: {:.2} ({:+.2}%)", dbu_area(d, td_delta as f64), pct));
    }
    let new_area: i64 = np.nbs.iter().map(nesterov_insts_area).sum();
    let diff = (100.0 * (new_area - original_area) as f64 / original_area as f64) as f32;
    log.info("GPL", 1014, format!("Final placement area: {:.2} ({:+.2}%)", dbu_area(d, new_area as f64), diff));
    if np.num_region_diverged > 0 {
        let (code, msg) = np.diverge.unwrap_or((0, ""));
        if np.allow_divergence_recovery {
            log.warn("GPL", code, msg);
        } else {
            return log.error("GPL", code, msg);
        }
    }
    Ok(iter)
}

/// The probes' ordinal (the instrumented reference's dump counter), for `VYG_NP_CELLS_AT`.
fn vyg_dump_count() -> usize {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream rule (`isDiverged`, #11560 at the pin): a divergence with a saved min-HPWL snapshot
    /// resumes from it at most 3 times (GPL-0998), a further revert only after a new snapshot;
    /// once reverted, a divergence with no new snapshot (or a 4th) reverts and STOPS (GPL-0997);
    /// never reverted and no snapshot, or reverts disabled, is GPL-0307. Before the pin every
    /// divergence reverted and stopped.
    #[test]
    fn a_divergence_resumes_from_the_min_hpwl_snapshot_up_to_three_times() {
        let s = |saved, reverts| LoopSnapshots { diverge_saved: saved, diverge_reverts: reverts, ..LoopSnapshots::default() };
        assert_eq!(diverge_fallback(&s(true, 0), false), DivergeFallback::RevertAndResume);
        assert_eq!(diverge_fallback(&s(true, 2), false), DivergeFallback::RevertAndResume);
        assert_eq!(diverge_fallback(&s(true, 3), false), DivergeFallback::RevertAndStop, "a 4th revert stops");
        assert_eq!(diverge_fallback(&s(false, 1), false), DivergeFallback::RevertAndStop, "no new snapshot since the revert");
        assert_eq!(diverge_fallback(&s(false, 0), false), DivergeFallback::Error);
        assert_eq!(diverge_fallback(&s(true, 0), true), DivergeFallback::Error, "-disable_revert_if_diverge");
        assert_eq!(diverge_fallback(&s(false, 1), true), DivergeFallback::Error);
    }

    /// Upstream rule (`tryRoutabilityDivergeRecovery`, #11560 + a8c132150a): only with the
    /// routability snapshot saved, at most 2 attempts; with routability on, attempts 1 then 2; with
    /// routability off, straight to the last attempt, and none at all once the min-HPWL snapshot
    /// (sharing the buffer) was saved or reverted to.
    #[test]
    fn the_routability_recovery_is_tried_twice_and_never_over_a_min_hpwl_snapshot() {
        let s = |route_saved, attempts, saved, reverts| LoopSnapshots { route_saved, route_attempts: attempts, diverge_saved: saved, diverge_reverts: reverts, ..LoopSnapshots::default() };
        assert_eq!(routability_recovery_attempt(&s(false, 0, false, 0), true), None, "no routability snapshot");
        assert_eq!(routability_recovery_attempt(&s(true, 0, false, 0), true), Some(1));
        assert_eq!(routability_recovery_attempt(&s(true, 1, true, 0), true), Some(2), "routability on: the min-HPWL snapshot is not consulted");
        assert_eq!(routability_recovery_attempt(&s(true, 2, false, 0), true), None, "two attempts made");
        assert_eq!(routability_recovery_attempt(&s(true, 0, false, 0), false), Some(MAX_ROUTABILITY_DIVERGE_ATTEMPTS), "off: the last at once");
        assert_eq!(routability_recovery_attempt(&s(true, 0, true, 0), false), None);
        assert_eq!(routability_recovery_attempt(&s(true, 0, false, 1), false), None);
    }

    /// Upstream rule (`doNesterovPlace`, e27117b72a): out of iterations, the min-HPWL snapshot is
    /// taken (GPL-0121) only with one saved (or reverted to), an overflow no worse and an HPWL
    /// strictly better; converging before the limit, or reverts disabled, never.
    #[test]
    fn running_out_of_iterations_takes_a_better_min_hpwl_snapshot_only() {
        let s = |saved, reverts, hpwl| LoopSnapshots { diverge_saved: saved, diverge_reverts: reverts, diverge_hpwl: hpwl, ..LoopSnapshots::default() };
        let take = |iter, disable, snap: &LoopSnapshots, snap_ov, ov, hpwl| max_iter_takes_min_hpwl_snapshot(iter, 100, disable, snap, snap_ov, ov, hpwl);
        assert!(take(100, false, &s(true, 0, 90), 0.1, 0.1, 100), "equal overflow, lower HPWL");
        assert!(take(100, false, &s(false, 1, 90), 0.1, 0.2, 100), "reverted earlier, no new snapshot");
        assert!(!take(99, false, &s(true, 0, 90), 0.1, 0.2, 100), "converged before the limit");
        assert!(!take(100, true, &s(true, 0, 90), 0.1, 0.2, 100), "-disable_revert_if_diverge");
        assert!(!take(100, false, &s(false, 0, 90), 0.1, 0.2, 100), "no snapshot");
        assert!(!take(100, false, &s(true, 0, 90), 0.3, 0.2, 100), "snapshot overflow worse");
        assert!(!take(100, false, &s(true, 0, 100), 0.1, 0.2, 100), "HPWL not strictly lower");
    }

    // Rule (dbInst::swapMaster): a swapped instance keeps its terminals, matched by name, and lists
    // them in the new master's order. Here x1's master goes from A VDD Y to A Y VDD: its pin Y is
    // still Y's, and VDD, which has no pin, still has none (by place, VDD took Y's). x0 is removed.
    #[test]
    fn a_resized_cells_pins_are_found_by_terminal_name() {
        let mut t = TermNames::default();
        let (a, y) = (t.id("A"), t.id("Y"));
        assert_eq!((t.id("A"), t.id("Y")), (a, y), "a name has one id");
        let vdd = t.id("VDD");
        let mut keys = vec![PinKey::Inst(0, y), PinKey::Inst(1, a), PinKey::Inst(1, y), PinKey::Port("in".into())];
        let ix = rekey_pins(&mut keys, &[GONE, 0]);
        let found: Vec<Option<usize>> = [a, y, vdd].iter().map(|&m| ix.get(&(0, m)).copied()).collect();
        assert_eq!(found, [Some(1), Some(2), None]);
        assert_eq!(keys, [PinKey::Inst(GONE, y), PinKey::Inst(0, a), PinKey::Inst(0, y), PinKey::Port("in".into())]);
        assert_eq!(rekey_pins(&mut keys, &[0]).len(), 2, "a removed instance's pin stays removed at the next edit");
    }

    /// Upstream rule (`fixPointers`, 62f47d8e56 at the pin): a terminal with a placer pin on a net
    /// gpl places keeps its pin; with a pin on a net gpl does not place it is GPL-0335; a terminal
    /// that never had a pin (a supply pin) is not asked.
    #[test]
    fn a_placer_pin_moved_to_a_net_gpl_does_not_place_is_an_error() {
        assert!(!pin_on_unplaced_net(true, true));
        assert!(pin_on_unplaced_net(true, false));
        assert!(!pin_on_unplaced_net(false, false));
    }

    /// Upstream rule (`runRoutability`, d5336340f4/81764ed411): the first iteration at routability's
    /// end with the cells still moving starts the wait (GPL-0099), later unsettled ones do not
    /// restart it; the first settled one ends it with the extra iterations since its start
    /// (GPL-0103); settled with no wait logs nothing; below the end nothing happens.
    #[test]
    fn the_routability_settle_wait_starts_once_and_counts_its_extra_iterations() {
        assert_eq!(settle_wait_step(-1, 40, true, false), (40, SettleWait::Started));
        assert_eq!(settle_wait_step(40, 41, true, false), (40, SettleWait::Nothing), "still waiting");
        assert_eq!(settle_wait_step(40, 47, true, true), (-1, SettleWait::Finished(7)));
        assert_eq!(settle_wait_step(-1, 50, true, true), (-1, SettleWait::Nothing), "settled at once");
        assert_eq!(settle_wait_step(-1, 30, false, false), (-1, SettleWait::Nothing), "end not reached");
    }

    /// Upstream rule (`IoPinBase`, #12118 in the f11b4276 pin): a mirror follower's constraint
    /// region (odb's copy of its master's) is not read as its own, box or edge.
    #[test]
    fn a_mirror_followers_copied_region_is_not_its_own() {
        let mut p = io_port("b", None, false, false);
        p.constraint = Some((0, 10, 0, 20));
        assert_eq!(p.own_constraint(), Some((0, 10, 0, 20)));
        p.is_mirrored = true;
        assert_eq!(p.own_constraint(), None);
    }

    /// Upstream rule (`isRoutabilityGplIter`, #12214 in the f11b4276 pin): a pending routability
    /// pass keeps an iteration a routability one below the end overflow; nothing before the snapshot.
    #[test]
    fn a_pending_routability_pass_is_a_routability_iteration() {
        assert!(is_routability_gpl_iter(true, true, 0.1, 0.3), "pending, below the end overflow");
        assert!(is_routability_gpl_iter(true, false, 0.4, 0.3));
        assert!(!is_routability_gpl_iter(true, false, 0.2, 0.3));
        assert!(!is_routability_gpl_iter(false, true, 0.9, 0.3), "no snapshot yet");
    }

    /// Upstream rule (#12068, in the f11b4276 pin): after a non-virtual timing-driven pass the
    /// min-HPWL snapshot is the pass's at overflow <= 0.25, else forgotten; `resetMinSumOverflow`
    /// also forgets the last reported overflow and HPWL.
    #[test]
    fn a_timing_driven_pass_restarts_the_divergence_memory() {
        assert_eq!(td_min_hpwl(0.25, 7), (7, true));
        assert_eq!(td_min_hpwl(0.3, 7), (i64::MAX, false), "above 0.25: no minimum");
        let base = Base { group: None, region_bbox: crate::placer_base::Rect { lx: 0, ly: 0, ux: 10, uy: 10 }, region_area: 100, place_insts: vec![], fixed_insts: vec![], dummies: vec![], place_insts_area: 0, non_place_insts_area: 0, std_insts_area: 0, macro_insts_area: 0 };
        let mut nb = Nb::new(&base, None, &Opts::default());
        (nb.min_sum_overflow, nb.hpwl_with_min_sum_overflow, nb.prev_reported_overflow_unscaled, nb.prev_reported_hpwl) = (0.1, 5.0, 0.3, 9);
        nb.reset_min_sum_overflow();
        assert_eq!((nb.min_sum_overflow, nb.hpwl_with_min_sum_overflow, nb.prev_reported_overflow_unscaled, nb.prev_reported_hpwl), (1e30, 1e30, 0.0, 0));
    }

    /// Upstream rule (`nesterovUpdateStepLength`, #12064 in the f11b4276 pin): gradients unchanged
    /// by a nonzero move keep the step and do not diverge; a zero move with zero gradient change
    /// (0/0) still diverges; the 0.95 and 0.01 branches as before.
    #[test]
    fn a_move_that_leaves_the_gradients_unchanged_keeps_the_step() {
        assert_eq!(step_length_rule(0.5, 1e-4, 0.0), (0.5, false, false));
        assert_eq!(step_length_rule(0.5, 0.0, 0.0), (0.5, false, true), "0/0 diverges");
        assert_eq!(step_length_rule(0.5, f32::NAN, 1.0), (0.5, false, true));
        assert_eq!(step_length_rule(0.5, 1.0, 1.0), (1.0, false, false), "over 0.95 of the old");
        assert_eq!(step_length_rule(0.5, 0.001, 1.0), (0.01, false, false), "clamped");
        assert_eq!(step_length_rule(0.5, 0.2, 1.0), (0.2, true, false));
    }

    /// Upstream rule (`spreadStackedGCells`, OpenROAD #12408/#12411): a stack of 5 goes on a 3 x 2
    /// grid one cell pitch apart, centred on the stack; in a region too narrow for the columns the
    /// pitch shrinks, and the grid is clamped into the region.
    #[test]
    fn a_stack_is_spread_on_a_near_square_grid() {
        let s = stack_slots(5, (1000, 1000), (100, 200), (0, 0, 10000, 10000));
        assert_eq!(s, vec![(900, 900), (1000, 900), (1100, 900), (900, 1100), (1000, 1100)]);
        // 9 cells, 250 wide for 3 columns: pitch 83, grid 249 wide, clamped to start at 0
        let s = stack_slots(9, (20, 5000), (100, 200), (0, 0, 250, 10000));
        assert_eq!(&s[..4], &[(41, 4800), (124, 4800), (207, 4800), (41, 5000)]);
        // 2 DBU for 3 columns: pitch 1 and a grid wider than the region, from its low edge
        let s = stack_slots(9, (1, 1), (100, 100), (0, 0, 2, 2));
        assert_eq!(&s[..3], &[(0, 0), (1, 0), (2, 0)]);
    }

    /// Upstream rule (`refreshWireLengthPreconditioners`, OpenROAD #12427): a cell's wirelength
    /// preconditioner is the sum of its pins' net weights (timing × custom), not its pin count;
    /// with every weight 1 the two agree.
    #[test]
    fn the_wirelength_preconditioner_sums_net_weights() {
        let net = |t: f32, c: f32| GNet { timing_weight: t, custom_weight: c, ..GNet::default() };
        let gnets = vec![net(1.0, 1.0), net(1.9, 1.0), net(1.0, 1.25)];
        let pin_net = vec![0, 1, 2, 1];
        assert_eq!(wl_preconditioner(&[0, 1, 2, 3], &gnets, &pin_net), ((1.0f32 + 1.9) + 1.25) + 1.9);
        assert_eq!(wl_preconditioner(&[], &gnets, &pin_net), 0.0);
        let ones = vec![net(1.0, 1.0); 3];
        assert_eq!(wl_preconditioner(&[0, 1, 2, 3], &ones, &pin_net), 4.0);
    }

    /// Upstream rule (`spreadStackedGCells` keys, #12411 + d63f311de6): cells stack only with the
    /// same nets at the same pin offsets; a net of one pin is ignored and the pin order is not.
    #[test]
    fn stacked_cells_need_identical_pins() {
        let a = stack_pins([(7, 3, 10, 0), (2, 2, -5, 0), (9, 1, 0, 0)].into_iter());
        let b = stack_pins([(2, 2, -5, 0), (7, 3, 10, 0)].into_iter());
        assert_eq!(a, b);
        assert_eq!(a, vec![(2, -5, 0), (7, 10, 0)]);
        let c = stack_pins([(2, 2, -5, 0), (7, 3, 11, 0)].into_iter());
        assert_ne!(a, c);
    }

    /// Upstream rule (`CpuFftBackend` at the f11b4276 pin, #12051): `wx = PI * i / binCntX`; `wy =
    /// PI * i / binCntY * binSizeX / binSizeY` (at 4155ac31 the ratio was inverted). Square bins:
    /// the two agree; bins twice as wide as tall double wy.
    #[test]
    fn fft_wavenumbers_scale_y_by_bin_width_over_height() {
        assert_eq!(wavenumber_x(0, 64), 0.0);
        assert_eq!(wavenumber_x(32, 64), std::f32::consts::FRAC_PI_2);
        assert_eq!(wavenumber_y(32, 64, 3.0, 3.0), wavenumber_x(32, 64), "square bins");
        assert_eq!(wavenumber_y(32, 64, 2.0, 1.0), std::f32::consts::PI, "bin_x / bin_y = 2");
        assert_eq!(wavenumber_y(32, 64, 1.0, 2.0), std::f32::consts::FRAC_PI_4, "bin_x / bin_y = 1/2");
    }

    /// Upstream rule (4155ac3, `NesterovBaseCommon::createCbkGCell` + `Instance::copyDbLocation`):
    /// an instance the resizer creates and removes in one call (simple01-td-restart: repair_design's
    /// `fanout1`, removed by `fullyRebuffer`) still gets its cell at `inDbInstCreate` — at the
    /// origin, padded left and right by the site width since it is not fixed, its area on
    /// `delta_area_` — and the resizer's `setLocation` then sets the cell's boxes to the database
    /// box, unpadded (`moveGCell`); a BLOCK master or one more than six rows tall is a macro.
    #[test]
    fn a_cell_created_and_removed_in_one_call_is_made_at_the_callback() {
        let m = crate::timing_driven::EventMaster { width: 760, height: 1400, core_auto_placeable: true, is_block: false };
        let (inst, b) = create_cbk_gcell_gone(&m, 2, 1, 190, 1400).expect("a buffer is not a macro");
        assert_eq!((inst.lx, inst.ly, inst.ux, inst.uy), (-380, 0, 950, 1400), "padded at the origin");
        assert!(inst.db.is_none() && !inst.fixed && !inst.macro_);
        assert_eq!((b.lx, b.ly, b.ux, b.uy), (0, 0, 760, 1400), "the cell on the database box, unpadded");
        assert!(create_cbk_gcell_gone(&crate::timing_driven::EventMaster { is_block: true, ..m }, 0, 0, 190, 1400).is_none());
        assert!(create_cbk_gcell_gone(&crate::timing_driven::EventMaster { height: 7 * 1400, ..m }, 0, 0, 190, 1400).is_none(), "over six rows: a macro");
        assert!(create_cbk_gcell_gone(&crate::timing_driven::EventMaster { height: 6 * 1400, ..m }, 0, 0, 190, 1400).is_some(), "six rows: still a cell");
    }

    /// An IO placer over a 100 x 80 die with every pin free on the whole perimeter.
    fn io_state(gpins: Vec<Option<usize>>) -> IoState {
        let n = gpins.len();
        let die = Die { lx: 0.0, ly: 0.0, ux: 100.0, uy: 80.0 };
        IoState {
            die,
            names: (0..n).map(|i| format!("p{i}")).collect(),
            gpins,
            pin_size: vec![(1, 1); n],
            boxes: vec![None; n],
            segs: vec![Vec::new(); n],
            free: io_pins::free_segments(&die, &[], [true; 4]),
            follower: vec![None; n],
            is_follower: vec![false; n],
            pairs: Vec::new(),
            edge_slots: Default::default(),
            edge_slot_layers: Default::default(),
            axis_slots: Default::default(),
            ring: Vec::new(),
            ring_begin: [0; 4],
            prev: vec![FloatPoint::default(); n],
            cur: vec![FloatPoint::default(); n],
            next: vec![FloatPoint::default(); n],
            snapshot: vec![FloatPoint::default(); n],
            last: vec![(i32::MIN, i32::MIN); n],
            last_layer: vec![None; n],
            top: None,
            next_calls: 0,
        }
    }

    /// Upstream rule (`IoPinBase::updateDb`): a pin is written at its position rounded, on the
    /// layer of its slot — a pin on the same slot coordinate of the same edge as an earlier one on
    /// the next layer there — never under half that layer's width; a pin whose position and layer
    /// are those of the last write is not written again.
    #[test]
    fn io_pins_are_written_on_their_slot_layer_only_when_moved() {
        let mut io = io_state(vec![Some(0), Some(1)]);
        let bottom = io_pins::Edge::Bottom.index();
        io.edge_slots[bottom] = vec![10.0, 10.0, 20.0];
        io.edge_slot_layers[bottom] = vec![("metal2".into(), 140), ("metal4".into(), 280), ("metal2".into(), 140)];
        io.cur = vec![FloatPoint::new(10.2, 0.0), FloatPoint::new(9.8, 0.0)];
        let mut log = Log::default();
        let first = io.update_db(&mut log);
        assert_eq!(first, vec![("p0".into(), "metal2".into(), (-60, -70, 80, 70)), ("p1".into(), "metal4".into(), (-130, -140, 150, 140))]);
        assert_eq!(io.update_db(&mut log), Vec::<IoWrite>::new(), "nothing moved: nothing written");
        io.cur[1] = FloatPoint::new(19.6, 0.0);
        assert_eq!(io.update_db(&mut log), vec![("p1".to_string(), "metal2".to_string(), (-50, -70, 90, 70))]);
        assert_eq!(log.trace.len(), 6, "every pin probed at every write");
    }

    fn io_port(name: &str, net: Option<usize>, fixed: bool, placed: bool) -> crate::placer_base::IoPort {
        crate::placer_base::IoPort { name: name.into(), net, bbox: None, fixed, placed, constraint: None, mirror: None, is_mirrored: false }
    }

    /// Upstream rule (`IoPinBase::IoPinBase`, 19901792578; place_ios_rd's `req_msg[0]`): every port
    /// with a net that is not FIXED is placed — a port the placer gave no GPin (a reset net) too,
    /// with no GPin; a FIXED port and a port with no net are not. The PLACED ones are counted.
    #[test]
    fn a_port_without_a_gpin_is_still_placed() {
        let ports = [io_port("a", Some(0), false, true), io_port("fixed", Some(1), true, true), io_port("nonet", None, false, false), io_port("reset", Some(2), false, false)];
        let gpin: HashMap<String, usize> = [("a".to_string(), 7), ("fixed".to_string(), 8)].into_iter().collect();
        let (movable, already) = movable_io_ports(&ports, &gpin);
        assert_eq!(movable, vec![(0, Some(7)), (3, None)]);
        assert_eq!(already, 1);
    }

    /// Upstream rule (`IoPinBase::seed`): a pin with no box and no GPin starts at the die centre,
    /// projected onto its locus; with no net box (`netBoxes` skips a null GPin) its optimum is
    /// where it is, so wirelength never moves it, and `placeGPins` has nothing to place.
    #[test]
    fn a_port_without_a_gpin_starts_at_the_projected_die_centre_and_stays() {
        let die = crate::placer_base::Rect { lx: 0, ly: 0, ux: 100, uy: 80 };
        assert_eq!(io_seed(die, None, &[], &[], &[]), (50.0, 40.0));
        let io = io_state(vec![None]);
        let (x, y) = io.project(0, 50.0, 40.0);
        // the nearest perimeter point of the centre of a 100 x 80 die: the bottom edge, first of a tie
        assert_eq!((x, y), (50.0, 0.0));
        let at = FloatPoint::new(x, y);
        assert_eq!(io.optimum(0, at, &[], &[], &[]), at, "no net boxes: the optimum is the current point");
        let mut gpins = vec![GPin { cx: 3, cy: 4, ..GPin::default() }];
        io.place_gpins(&mut gpins, IoIterate::Cur);
        assert_eq!((gpins[0].cx, gpins[0].cy), (3, 4), "no GPin of its own: nothing is placed");
    }

    /// Upstream rule (`NesterovPlaceVars`, `6ce7bdb41ad`): with no `-reference_hpwl`, the reference
    /// HPWL is max(floor 4.46e8, 0.01 x design HPWL). A design whose HPWL is above 4.46e10 takes the
    /// fraction (it took the whole HPWL before), a smaller one takes the floor, and a value the user
    /// sets wins over both.
    #[test]
    fn derived_reference_hpwl_is_a_hundredth_of_the_design_above_the_floor() {
        let big = derived_reference_hpwl(0.0, 100_000_000_000);
        assert_eq!(big, 0.01_f32 * 100_000_000_000_i64 as f32, "the f32 product, as upstream computes it");
        assert!((big - 1.0e9).abs() < 1.0e3 && big != 1.0e11_f32, "a hundredth of the HPWL, not all of it: {big}");
        assert_eq!(derived_reference_hpwl(0.0, 1_000_000_000), 446_000_000.0);
        assert_eq!(derived_reference_hpwl(0.0, 44_600_000_000), 446_000_000.0);
        assert_eq!(derived_reference_hpwl(123.0, 100_000_000_000), 123.0);
    }

    /// A cluster cell is not its instances' bounding box: it is centred on that box's integer
    /// centre and holds their total area at the core's aspect ratio, each side truncated.
    #[test]
    fn cluster_box_is_the_total_area_at_the_core_aspect() {
        use crate::placer_base::{Instance, Rect};
        let inst = |lx, ly, ux, uy| Instance { db: None, lx, ly, ux, uy, fixed: false, macro_: false, locked: false, db_off_x: 0, db_off_y: 0 };
        let c = Common { site_x: 1, site_y: 1, insts: vec![inst(0, 0, 10, 10), inst(31, 0, 41, 10)], nets: vec![], pins: 0 };
        let d = Design { core: Rect { lx: 0, ly: 0, ux: 200, uy: 100 }, ..Design::default() };
        // bbox (0,0)-(41,10): centre (20, 5); area 200 at aspect 2 is 20 x 10 — not 41 x 10
        assert_eq!(cluster_box(&c, &[0, 1], &d), (10, 0, 30, 10));
        // area 3: height sqrt(1.5) = 1.2247, width 2.4495 about (0, 0): each end truncated toward 0
        let c = Common { insts: vec![inst(-1, -1, 2, 0)], ..c };
        assert_eq!(cluster_box(&c, &[0], &d), (-1, 0, 1, 0));
    }

    /// Rule (`GCell::setSize`): the box is rebuilt about its integer centre from halves, so an
    /// odd size loses one — an inflated 7-wide cell is 6 wide.
    #[test]
    fn set_size_rebuilds_from_halves() {
        let mut g = GCell { lx: 0, ly: 0, ux: 10, uy: 4, ..GCell::default() };
        set_size(&mut g, 7, 5);
        assert_eq!((g.lx, g.ly, g.ux, g.uy), (2, 0, 8, 4));
    }

    /// Rule (`RouteBase::inflateCell` with an area limit, the late inflation of a timing-driven
    /// pass's new cells after routability has ended): the ratio is capped at 1 + limit / area, each
    /// side scaled by its square root and rounded DOWN to an even size (not to nearest, as ordinary
    /// routability inflation is); a side that would shrink, no gain, or a gain over the limit
    /// leaves the cell alone and adds 0.
    #[test]
    fn late_inflation_rounds_down_to_even_within_the_limit() {
        // 10 x 4, ratio 2 unlimited by a large budget: sqrt 2 -> 14.14 -> 14, 5.65 -> 4
        let mut g = GCell { lx: 0, ly: 0, ux: 10, uy: 4, ..GCell::default() };
        assert_eq!(inflate_cell_limited(&mut g, 2.0, 1_000), 14 * 4 - 40);
        assert_eq!((g.dx(), g.dy()), (14, 4));
        // the cap: 1 + 20 / 40 = 1.5 -> 12.24 -> 12, 4.89 -> 4: +8, within 20
        let mut g = GCell { lx: 0, ly: 0, ux: 10, uy: 4, ..GCell::default() };
        assert_eq!(inflate_cell_limited(&mut g, 3.0, 20), 12 * 4 - 40);
        // a limit too small for one even step: no change
        let mut g = GCell { lx: 0, ly: 0, ux: 10, uy: 4, ..GCell::default() };
        assert_eq!(inflate_cell_limited(&mut g, 3.0, 4), 0);
        assert_eq!((g.dx(), g.dy()), (10, 4));
        // an odd side rounds down below itself: refused (7 * 1.1 = 7.7 -> 6 < 7)
        let mut g = GCell { lx: 0, ly: 0, ux: 7, uy: 8, ..GCell::default() };
        assert_eq!(inflate_cell_limited(&mut g, 1.21, 1_000), 0);
        // ratio at most 1, or not finite: nothing
        assert_eq!(inflate_cell_limited(&mut GCell { ux: 10, uy: 4, ..GCell::default() }, 1.0, 1_000), 0);
        assert_eq!(inflate_cell_limited(&mut GCell { ux: 10, uy: 4, ..GCell::default() }, f32::NAN, 1_000), 0);
    }

    /// Rule (`%.4g`): the exponent comes from the rounded `%e` form; 1e30 prints as `1e+30`.
    #[test]
    fn g_format_with_precision() {
        assert_eq!(fmt_g_prec(1e30, 4), "1e+30");
        assert_eq!(fmt_g_prec(0.29794, 4), "0.2979");
        assert_eq!(fmt_g_prec(9999.6, 4), "1e+04");
        assert_eq!(fmt_g_prec(0.00012345, 4), "0.0001234");
    }

    /// Rule (`fastExp`): `(1 + x/1024)` squared ten times, in float — not `exp`.
    #[test]
    fn fast_exp_is_ten_squarings() {
        assert_eq!(fast_exp(0.0), 1.0);
        let mut e = 1.0f32 - 1.0 / 1024.0;
        for _ in 0..10 {
            e *= e;
        }
        assert_eq!(fast_exp(-1.0), e);
        assert_ne!(fast_exp(-1.0), (-1.0f32).exp(), "an approximation, and the bits are the approximation's");
    }

    /// Rule (the progress table, fmt `{:13.6e}` / `{:9.2e}`): a sign and two exponent digits.
    #[test]
    fn exponent_format_is_fmts() {
        assert_eq!(fmt_e(2124.479, 6, 13), " 2.124479e+03");
        assert_eq!(fmt_e(2.36e-11, 2, 9), " 2.36e-11");
        assert_eq!(fmt_g(0.0512), "0.0512");
        assert_eq!(fmt_g(1.5e-7), "1.5e-07");
    }

    /// Rule (`roundDownToPowerOfTwo`, the bin aspect ratio).
    #[test]
    fn aspect_ratio_rounds_down_to_a_power_of_two() {
        assert_eq!(round_down_to_power_of_two(1), 1);
        assert_eq!(round_down_to_power_of_two(3), 2);
        assert_eq!(round_down_to_power_of_two(1023), 512);
    }

    /// Rule (`updateBinsNonPlaceArea`): overlapping fixed cells count once in the union.
    #[test]
    fn union_area_counts_overlap_once() {
        assert_eq!(union_area(&[(0, 0, 10, 10), (5, 5, 15, 15)]), 175);
        assert_eq!(union_area(&[(0, 0, 10, 10), (0, 0, 10, 10)]), 100);
        assert_eq!(union_area(&[]), 0);
    }

    /// Rule (`getDistance`): a float sum, then `sqrt(sum / (2.0 · n))` in double.
    #[test]
    fn distance_is_rms_per_coordinate() {
        let a = [FloatPoint::new(0.0, 0.0), FloatPoint::new(3.0, 4.0)];
        let b = [FloatPoint::new(0.0, 0.0), FloatPoint::new(0.0, 0.0)];
        assert_eq!(distance(&a, &b), (25.0f64 / 4.0).sqrt() as f32);
    }
}
