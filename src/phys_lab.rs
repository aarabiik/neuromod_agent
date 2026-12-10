//! 100% Pure-Rust 3D Physical Development Environment (`PhysLab`) for DualWeight.
//! Real-time 3D physics simulation (Symplectic Euler at 20 Hz with 4 substeps):
//! - Dynamic & fixed 3D bodies (crystals, electrodes, coils, lasers, nanoparticles, fluids, springs)
//! - Real forces: gravity, Stokes drag, Brownian thermal noise (sqrt(T)), Coulomb/E-field,
//!   Lorentz magnetic force q*(v x B), SAW standing acoustic traps (-grad U), Hookean springs
//! - Thermal ODE: laser heating, ambient cooling, physical overheat detection
//! - DualWeight's embodied 3D manipulator arm + live telemetry fed into EmbodiedSensorium!

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabBody {
    pub id: String,
    pub label: String,
    pub shape: String, // "box"|"sphere"|"cylinder"|"crystal"|"coil"|"laser"|"electrode"|"fluid"
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub size: [f32; 3],
    pub color: [f32; 3],
    pub alpha: f32,
    pub glow: f32,
    pub mass: f32,
    pub charge: f32,
    pub fixed: bool,
    pub temp_k: f32,
    pub max_temp_k: f32,
    pub overheated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabSpring {
    pub a: String,
    pub b: String,
    pub rest_len: f32,
    pub k: f32,
    pub damping: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabFields {
    pub env_name: String,
    pub gravity: [f32; 3],
    pub ambient_temp_k: f32,
    pub viscosity: f32,
    pub magnetic_b: [f32; 3],
    pub electric_e: [f32; 3],
    pub saw_active: bool,
    pub saw_amp: f32,
    pub saw_freq: f32,
    pub saw_phase: f32,
    pub laser_active: bool,
    pub laser_origin: [f32; 3],
    pub laser_target: [f32; 3],
    pub laser_power_w: f32,
    #[serde(default)]
    pub dipole_strength: f32,
    #[serde(default)]
    pub cohesion_strength: f32,
    #[serde(default)]
    pub morph_target: String, // ""|"none"|"ring"|"cube"|"sphere"|"helix"|"bridge"|"chain"
}

impl Default for LabFields {
    fn default() -> Self {
        Self {
            env_name: "вода (300 K)".to_string(),
            gravity: [0.0, -9.81, 0.0],
            ambient_temp_k: 300.0,
            viscosity: 2.2,
            magnetic_b: [0.0, 0.0, 0.0],
            electric_e: [0.0, 0.0, 0.0],
            saw_active: true,
            saw_amp: 9.5,
            saw_freq: 3.14159,
            saw_phase: 0.0,
            laser_active: false,
            laser_origin: [0.0, 2.3, 0.0],
            laser_target: [0.0, 0.25, 0.0],
            laser_power_w: 0.0,
            dipole_strength: 0.0,
            cohesion_strength: 0.0,
            morph_target: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabArm {
    pub pos: [f32; 3],
    pub target: [f32; 3],
    pub beam_active: bool,
    pub beam_target: [f32; 3],
    pub action_note: String,
}

impl Default for LabArm {
    fn default() -> Self {
        Self {
            pos: [1.6, 1.9, 1.2],
            target: [0.0, 1.45, 0.0],
            beam_active: true,
            beam_target: [0.0, 0.25, 0.0],
            action_note: "Калибровка акустического SAW-чипа на кристалле LiNbO3".to_string(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LabMetrics {
    pub total_bodies: usize,
    pub dynamic_bodies: usize,
    pub mean_kinetic_energy: f32,
    pub max_temp_k: f32,
    pub overheated_count: usize,
    pub trap_stability: f32,
    pub sim_time_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysLab {
    pub title: String,
    pub bodies: Vec<LabBody>,
    pub springs: Vec<LabSpring>,
    pub fields: LabFields,
    pub arm: LabArm,
    pub metrics: LabMetrics,
    rng_state: u64,
}

impl Default for PhysLab {
    fn default() -> Self {
        Self::new_saw_demo()
    }
}

impl PhysLab {
    pub fn new_saw_demo() -> Self {
        let mut lab = Self {
            title: "SAW Акустическая матрица (LiNbO3)".to_string(),
            bodies: Vec::new(),
            springs: Vec::new(),
            fields: LabFields::default(),
            arm: LabArm::default(),
            metrics: LabMetrics::default(),
            rng_state: 0x5A17_F00D_CAFE_1337,
        };
        lab.bodies.push(LabBody {
            id: "crystal".into(), label: "Кристалл LiNbO3".into(), shape: "crystal".into(),
            pos: [0.0, 0.12, 0.0], vel: [0.0; 3], size: [2.8, 0.24, 2.8],
            color: [0.22, 0.52, 0.78], alpha: 0.92, glow: 0.18,
            mass: 10.0, charge: 0.0, fixed: true, temp_k: 300.0, max_temp_k: 520.0, overheated: false,
        });
        for (id, lbl, pos, size) in [
            ("idt_n", "IDT-Север", [0.0, 0.27, -1.22], [2.2, 0.08, 0.22]),
            ("idt_s", "IDT-Юг", [0.0, 0.27, 1.22], [2.2, 0.08, 0.22]),
            ("idt_w", "IDT-Запад", [-1.22, 0.27, 0.0], [0.22, 0.08, 2.2]),
            ("idt_e", "IDT-Восток", [1.22, 0.27, 0.0], [0.22, 0.08, 2.2]),
        ] {
            lab.bodies.push(LabBody {
                id: id.into(), label: lbl.into(), shape: "electrode".into(),
                pos, vel: [0.0; 3], size, color: [0.92, 0.74, 0.25], alpha: 1.0, glow: 0.35,
                mass: 1.0, charge: 0.0, fixed: true, temp_k: 304.0, max_temp_k: 650.0, overheated: false,
            });
        }
        lab.bodies.push(LabBody {
            id: "chamber".into(), label: "Микрофлюидная камера".into(), shape: "fluid".into(),
            pos: [0.0, 0.38, 0.0], vel: [0.0; 3], size: [2.1, 0.28, 2.1],
            color: [0.18, 0.65, 0.85], alpha: 0.20, glow: 0.08,
            mass: 5.0, charge: 0.0, fixed: true, temp_k: 300.0, max_temp_k: 373.0, overheated: false,
        });
        lab.spawn_swarm(24, 0.085, 1.75, 0.38, [0.35, 0.95, 0.85], 0.06, 0.0);
        lab.recompute_metrics();
        lab
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn next_uniform(&mut self) -> f32 { ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32) }
    #[inline]
    fn next_normal(&mut self) -> f32 { (self.next_uniform() + self.next_uniform() + self.next_uniform() + self.next_uniform() - 2.0) * 1.7320508 }

    pub fn spawn_swarm(&mut self, count: usize, radius: f32, area: f32, y: f32, color: [f32; 3], mass: f32, charge: f32) {
        let n = count.clamp(1, 64);
        let d = (radius * 2.0).clamp(0.05, 0.45);
        for i in 0..n {
            if self.bodies.len() >= 96 { break; }
            let x = (self.next_uniform() - 0.5) * area;
            let z = (self.next_uniform() - 0.5) * area;
            let yy = y + (self.next_uniform() - 0.5) * 0.14;
            let id = format!("p_{}_{}", self.bodies.len(), i);
            let vx = (self.next_uniform() - 0.5) * 0.4;
            let vz = (self.next_uniform() - 0.5) * 0.4;
            self.bodies.push(LabBody {
                id, label: format!("Частица #{}", i + 1), shape: "sphere".into(),
                pos: [x, yy.max(0.28), z],
                vel: [vx, 0.0, vz],
                size: [d, d, d], color, alpha: 1.0, glow: 0.55,
                mass: mass.max(0.005), charge, fixed: false,
                temp_k: self.fields.ambient_temp_k, max_temp_k: 900.0, overheated: false,
            });
        }
    }
    /// Advance 3D physics by `dt_secs` (4 symplectic substeps: gravity, Stokes drag, Brownian sqrt(T), Lorentz, SAW traps, springs, thermal ODE).
    pub fn step(&mut self, dt_secs: f32) {
        let total_dt = dt_secs.clamp(0.005, 0.1);
        let substeps = 4usize;
        let dt = total_dt / substeps as f32;
        self.metrics.sim_time_s += total_dt as f64;

        let t = self.metrics.sim_time_s as f32;
        // Embodied cerebellar tracking: if laser isn't pinning the arm, smoothly inspect hottest or most active body!
        if !self.fields.laser_active && !self.bodies.is_empty() {
            let mut focus_idx: Option<usize> = None;
            let mut best_score = -1.0f32;
            for (i, b) in self.bodies.iter().enumerate() {
                let thermal_urg = if b.overheated { 10.0 } else { (b.temp_k - self.fields.ambient_temp_k).max(0.0) * 0.02 };
                let speed = if !b.fixed { (b.vel[0]*b.vel[0] + b.vel[1]*b.vel[1] + b.vel[2]*b.vel[2]).sqrt() } else { 0.0 };
                // Gently cycle attention across dynamic/active parts via slow phase modulation (no abrupt jumps)
                let wave = 0.25 * (t * 0.35 + i as f32 * 0.9).sin();
                let score = thermal_urg + speed * 0.6 + if !b.fixed { 0.4 + wave } else { 0.0 };
                if score > best_score {
                    best_score = score;
                    focus_idx = Some(i);
                }
            }
            if let Some(fi) = focus_idx {
                let bp = self.bodies[fi].pos;
                self.arm.target = [bp[0] * 0.85, (bp[1] + 0.95).clamp(0.85, 2.3), bp[2] * 0.85];
                self.arm.beam_target = bp;
                self.arm.beam_active = true;
            }
        }
        let arm_lerp = (total_dt * 2.2).min(1.0);
        for k in 0..3 {
            let hover = if k == 1 { 0.06 * (t * 1.6).sin() } else { 0.0 };
            self.arm.pos[k] += (self.arm.target[k] + hover - self.arm.pos[k]) * arm_lerp;
        }
        if self.fields.saw_active {
            self.fields.saw_phase = (self.fields.saw_phase + total_dt * 0.45) % std::f32::consts::TAU;
        }

        let n = self.bodies.len();
        if n == 0 {
            self.recompute_metrics();
            return;
        }

        let spring_pairs: Vec<(usize, usize, f32, f32, f32)> = self
            .springs
            .iter()
            .filter_map(|sp| {
                let ia = self.bodies.iter().position(|b| b.id == sp.a)?;
                let ib = self.bodies.iter().position(|b| b.id == sp.b)?;
                Some((ia, ib, sp.rest_len, sp.k, sp.damping))
            })
            .collect();

        let surface_y = self
            .bodies
            .iter()
            .filter(|b| b.fixed && (b.shape == "crystal" || b.shape == "substrate"))
            .map(|b| b.pos[1] + b.size[1] * 0.5)
            .fold(0.0f32, f32::max);

        for _ in 0..substeps {
            let mut forces = vec![[0.0f32; 3]; n];
            let thermal_scale = (self.fields.ambient_temp_k.max(0.0) / 300.0).sqrt() * 0.14;
            let k_saw = self.fields.saw_freq.max(0.5);
            let saw_amp = self.fields.saw_amp;

            for i in 0..n {
                if self.bodies[i].fixed { continue; }
                let m = self.bodies[i].mass.max(0.005);
                let q = self.bodies[i].charge;
                let p = self.bodies[i].pos;
                let v = self.bodies[i].vel;

                let grav_scale = if self.fields.viscosity >= 1.5 { 0.12 } else { 1.0 };
                for ax in 0..3 { forces[i][ax] += m * self.fields.gravity[ax] * grav_scale; }

                let drag = self.fields.viscosity * m.powf(0.45);
                for ax in 0..3 { forces[i][ax] -= drag * v[ax]; }

                if thermal_scale > 1e-4 {
                    let kick = thermal_scale * m.sqrt() / dt.sqrt();
                    forces[i][0] += self.next_normal() * kick;
                    forces[i][1] += self.next_normal() * kick * 0.35;
                    forces[i][2] += self.next_normal() * kick;
                }

                if q.abs() > 1e-5 {
                    let b = self.fields.magnetic_b;
                    let e = self.fields.electric_e;
                    let vx_b = [v[1] * b[2] - v[2] * b[1], v[2] * b[0] - v[0] * b[2], v[0] * b[1] - v[1] * b[0]];
                    for ax in 0..3 { forces[i][ax] += q * (e[ax] + vx_b[ax]); }
                }

                if self.fields.saw_active && p[0].abs() < 1.35 && p[2].abs() < 1.35 {
                    let fx = saw_amp * m * (2.0 * k_saw * p[0] + self.fields.saw_phase).sin();
                    let fz = saw_amp * m * (2.0 * k_saw * p[2] + self.fields.saw_phase).sin();
                    let target_y = surface_y + 0.14;
                    let fy = -18.0 * m * (p[1] - target_y);
                    forces[i][0] += fx;
                    forces[i][1] += fy;
                    forces[i][2] += fz;
                }

                // Programmable Ferrohydrodynamic Magnetic Gradient Landscape (-grad U_coil)
                let mt = self.fields.morph_target.as_str();
                if !mt.is_empty() && mt != "none" {
                    let cy = surface_y + 0.65;
                    let target = match mt {
                        "ring" => {
                            let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt().max(1e-3);
                            let rad = 0.78f32;
                            [p[0] / r_xz * rad, cy, p[2] / r_xz * rad]
                        }
                        "sphere" => {
                            let dx = p[0];
                            let dy = p[1] - cy;
                            let dz = p[2];
                            let rr = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-3);
                            let rad = 0.56f32;
                            [dx / rr * rad, cy + dy / rr * rad, dz / rr * rad]
                        }
                        "cube" => {
                            let h = 0.48f32;
                            let cx = p[0].clamp(-h, h);
                            let cy_c = (p[1] - cy).clamp(-h, h);
                            let cz = p[2].clamp(-h, h);
                            // Pull onto nearest cube edge/shell for crisp geometric crystallization
                            [cx, cy + cy_c, cz]
                        }
                        "helix" => {
                            let idx = i as f32;
                            let ang = idx * 0.52 + t * 0.35;
                            let y_h = surface_y + 0.22 + ((idx % 24.0) / 24.0) * 1.15;
                            [0.52 * ang.cos(), y_h, 0.52 * ang.sin()]
                        }
                        "bridge" => {
                            let x_c = p[0].clamp(-0.95, 0.95);
                            let arch_y = surface_y + 0.18 + 0.68 * (1.0 - (x_c / 0.95).powi(2)).max(0.0);
                            [x_c, arch_y, p[2].clamp(-0.16, 0.16)]
                        }
                        "chain" => {
                            // Align into 4 vertical magnetorheological columns along Y
                            let gx = if p[0] >= 0.0 { 0.42 } else { -0.42 };
                            let gz = if p[2] >= 0.0 { 0.42 } else { -0.42 };
                            [gx, p[1].clamp(surface_y + 0.15, surface_y + 1.25), gz]
                        }
                        _ => p,
                    };
                    let k_grad = 34.0 * m;
                    forces[i][0] += k_grad * (target[0] - p[0]);
                    forces[i][1] += k_grad * (target[1] - p[1]);
                    forces[i][2] += k_grad * (target[2] - p[2]);
                }
            }

            for i in 0..n {
                for j in (i + 1)..n {
                    if (self.bodies[i].fixed && self.bodies[j].fixed) || self.bodies[i].shape == "fluid" || self.bodies[j].shape == "fluid" {
                        continue;
                    }
                    let dx = self.bodies[j].pos[0] - self.bodies[i].pos[0];
                    let dy = self.bodies[j].pos[1] - self.bodies[i].pos[1];
                    let dz = self.bodies[j].pos[2] - self.bodies[i].pos[2];
                    let r2 = dx * dx + dy * dy + dz * dz + 1e-6;
                    let r = r2.sqrt();
                    let min_r = 0.5 * (self.bodies[i].size[0] + self.bodies[j].size[0]);
                    let mut f_mag = 0.0f32;
                    if r < min_r && !self.bodies[i].fixed && !self.bodies[j].fixed {
                        f_mag += 28.0 * (min_r - r);
                    }
                    let qq = self.bodies[i].charge * self.bodies[j].charge;
                    if qq.abs() > 1e-5 {
                        f_mag += (0.8 * qq / (r2 + 0.04)).clamp(-12.0, 12.0);
                    }
                    let (ux, uy, uz) = (dx / r, dy / r, dz / r);
                    // Real 3D Magnetorheological Dipole-Dipole Chaining Force F ~ (1 - 3 cos^2 theta) / r^4 + Liquid Cohesion
                    let b_norm = (self.fields.magnetic_b[0].powi(2) + self.fields.magnetic_b[1].powi(2) + self.fields.magnetic_b[2].powi(2)).sqrt();
                    let dip = self.fields.dipole_strength;
                    if dip > 1e-4 && !self.bodies[i].fixed && !self.bodies[j].fixed && r > min_r * 0.85 && r < 1.15 {
                        let (bx, by, bz) = if b_norm > 1e-4 {
                            (self.fields.magnetic_b[0] / b_norm, self.fields.magnetic_b[1] / b_norm, self.fields.magnetic_b[2] / b_norm)
                        } else {
                            (0.0, 1.0, 0.0)
                        };
                        let cos_th = ux * bx + uy * by + uz * bz;
                        // Head-to-tail along B (3 cos^2 > 1) attracts strongly; side-by-side mildly repels -> real chains!
                        let r4 = (r2 + 0.03).powi(2);
                        let f_dd = (dip * 0.016 * (1.0 - 3.0 * cos_th * cos_th) / r4).clamp(-2.2, 1.4);
                        f_mag += f_dd;
                    }
                    if self.fields.cohesion_strength > 1e-4 && !self.bodies[i].fixed && !self.bodies[j].fixed && r > min_r && r < 0.72 {
                        // Short-range liquid-metal / ferrofluid cohesive surface tension (pulls neighbors together smoothly)
                        let f_coh = -(self.fields.cohesion_strength * 0.14 / (r2 + 0.04)).min(3.5);
                        f_mag += f_coh;
                    }
                    if f_mag.abs() > 1e-6 {
                        if !self.bodies[i].fixed { forces[i][0] -= ux * f_mag; forces[i][1] -= uy * f_mag; forces[i][2] -= uz * f_mag; }
                        if !self.bodies[j].fixed { forces[j][0] += ux * f_mag; forces[j][1] += uy * f_mag; forces[j][2] += uz * f_mag; }
                    }
                }
            }

            for &(ia, ib, rest, k, damp) in &spring_pairs {
                let dx = self.bodies[ib].pos[0] - self.bodies[ia].pos[0];
                let dy = self.bodies[ib].pos[1] - self.bodies[ia].pos[1];
                let dz = self.bodies[ib].pos[2] - self.bodies[ia].pos[2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
                let (ux, uy, uz) = (dx / r, dy / r, dz / r);
                let rel_v = (self.bodies[ib].vel[0] - self.bodies[ia].vel[0]) * ux
                    + (self.bodies[ib].vel[1] - self.bodies[ia].vel[1]) * uy
                    + (self.bodies[ib].vel[2] - self.bodies[ia].vel[2]) * uz;
                let f = k * (r - rest) + damp * rel_v;
                if !self.bodies[ia].fixed { forces[ia][0] += ux * f; forces[ia][1] += uy * f; forces[ia][2] += uz * f; }
                if !self.bodies[ib].fixed { forces[ib][0] -= ux * f; forces[ib][1] -= uy * f; forces[ib][2] -= uz * f; }
            }

            let amb_t = self.fields.ambient_temp_k;
            for i in 0..n {
                if self.fields.laser_active && self.fields.laser_power_w > 0.1 {
                    let dx = self.bodies[i].pos[0] - self.fields.laser_target[0];
                    let dy = self.bodies[i].pos[1] - self.fields.laser_target[1];
                    let dz = self.bodies[i].pos[2] - self.fields.laser_target[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < 0.45 {
                        self.bodies[i].temp_k += self.fields.laser_power_w * (1.0 - d2 / 0.45) * 2.4 * dt;
                    }
                }
                self.bodies[i].temp_k += (amb_t - self.bodies[i].temp_k) * 0.35 * dt;
                self.bodies[i].overheated = self.bodies[i].temp_k > self.bodies[i].max_temp_k;

                if self.bodies[i].fixed { continue; }
                let inv_m = 1.0 / self.bodies[i].mass.max(0.005);
                for k in 0..3 {
                    self.bodies[i].vel[k] = (self.bodies[i].vel[k] + forces[i][k] * inv_m * dt).clamp(-12.0, 12.0);
                    self.bodies[i].pos[k] += self.bodies[i].vel[k] * dt;
                }
                let rad = self.bodies[i].size[1] * 0.5;
                let floor_y = if self.bodies[i].pos[0].abs() < 1.35 && self.bodies[i].pos[2].abs() < 1.35 {
                    surface_y + rad
                } else {
                    rad
                };
                if self.bodies[i].pos[1] < floor_y {
                    self.bodies[i].pos[1] = floor_y;
                    if self.bodies[i].vel[1] < 0.0 { self.bodies[i].vel[1] *= -0.35; }
                }
                let bound = if self.fields.saw_active { 1.02 } else { 2.45 };
                for ax in [0usize, 2usize] {
                    if self.bodies[i].pos[ax] > bound { self.bodies[i].pos[ax] = bound; self.bodies[i].vel[ax] *= -0.5; }
                    else if self.bodies[i].pos[ax] < -bound { self.bodies[i].pos[ax] = -bound; self.bodies[i].vel[ax] *= -0.5; }
                }
            }
        }
        self.recompute_metrics();
    }

    pub fn recompute_metrics(&mut self) {
        let (mut dyn_cnt, mut ke_sum, mut max_t, mut over, mut trapped) = (0usize, 0.0f32, self.fields.ambient_temp_k, 0usize, 0usize);
        for b in &self.bodies {
            if b.temp_k > max_t { max_t = b.temp_k; }
            if b.overheated { over += 1; }
            if !b.fixed {
                dyn_cnt += 1;
                let v2 = b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2];
                ke_sum += 0.5 * b.mass * v2;
                if v2 < 0.22 { trapped += 1; }
            }
        }
        self.metrics.total_bodies = self.bodies.len();
        self.metrics.dynamic_bodies = dyn_cnt;
        self.metrics.mean_kinetic_energy = if dyn_cnt > 0 { ke_sum / dyn_cnt as f32 } else { 0.0 };
        self.metrics.max_temp_k = max_t;
        self.metrics.overheated_count = over;
        self.metrics.trap_stability = if dyn_cnt > 0 { trapped as f32 / dyn_cnt as f32 } else { 1.0 };
    }

    pub fn apply_commands_json(&mut self, json_str: &str) -> Result<String, String> {
        let val: Value = serde_json::from_str(json_str.trim()).map_err(|e| format!("Invalid <lab> JSON: {e}"))?;
        let cmds: Vec<Value> = if let Some(arr) = val.as_array() { arr.clone() } else if val.is_object() { vec![val] } else { return Err("Expected JSON array or object".into()); };
        let mut applied = 0usize;
        for c in cmds {
            match c["op"].as_str().unwrap_or("") {
                "clear" => {
                    self.bodies.clear();
                    self.springs.clear();
                    if let Some(t) = c["title"].as_str() { self.title = t.chars().take(64).collect(); }
                    if let Some(env) = c["env"].as_str() {
                        self.fields.env_name = env.to_string();
                        match env {
                            "vacuum" | "вакуум" => { self.fields.viscosity = 0.02; self.fields.ambient_temp_k = 4.0; }
                            "cryo" | "криостат" => { self.fields.viscosity = 0.01; self.fields.ambient_temp_k = 0.02; }
                            "air" | "воздух" => { self.fields.viscosity = 0.25; self.fields.ambient_temp_k = 295.0; }
                            _ => { self.fields.viscosity = 2.0; self.fields.ambient_temp_k = 300.0; }
                        }
                    }
                    if let Some(g) = c["gravity"].as_f64() { self.fields.gravity = [0.0, -(g as f32), 0.0]; }
                    if let Some(tk) = c["temp_k"].as_f64() { self.fields.ambient_temp_k = (tk as f32).clamp(0.01, 2000.0); }
                    self.fields.saw_active = false;
                    self.fields.laser_active = false;
                    self.fields.magnetic_b = [0.0; 3];
                    self.fields.electric_e = [0.0; 3];
                    self.fields.dipole_strength = 0.0;
                    self.fields.cohesion_strength = 0.0;
                    self.fields.morph_target.clear();
                    applied += 1;
                }
                "spawn" => {
                    if self.bodies.len() >= 96 { continue; }
                    let id = c["id"].as_str().map(str::to_string).unwrap_or_else(|| format!("obj_{}", self.bodies.len()));
                    let label = c["label"].as_str().unwrap_or(&id).to_string();
                    let shape = c["shape"].as_str().unwrap_or("box").to_string();
                    let pos = arr3(&c["pos"], [0.0, 0.5, 0.0]);
                    let vel = arr3(&c["vel"], [0.0; 3]);
                    let size = arr3(&c["size"], [0.4, 0.4, 0.4]);
                    let color = arr3(&c["color"], [0.4, 0.75, 0.95]);
                    let alpha = c["alpha"].as_f64().unwrap_or(if shape == "fluid" { 0.22 } else { 1.0 }) as f32;
                    let glow = c["glow"].as_f64().unwrap_or(0.2) as f32;
                    let mass = c["mass"].as_f64().unwrap_or(1.0).max(0.005) as f32;
                    let charge = c["charge"].as_f64().unwrap_or(0.0) as f32;
                    let fixed = c["fixed"].as_bool().unwrap_or(false);
                    let max_temp_k = c["max_temp_k"].as_f64().unwrap_or(800.0) as f32;
                    self.arm.target = [pos[0], (pos[1] + 0.9).clamp(0.8, 2.6), pos[2]];
                    self.arm.beam_active = true;
                    self.arm.beam_target = pos;
                    self.arm.action_note = format!("Установил: {label}");
                    self.bodies.retain(|b| b.id != id);
                    self.bodies.push(LabBody {
                        id, label, shape, pos, vel, size, color,
                        alpha: alpha.clamp(0.08, 1.0), glow: glow.clamp(0.0, 1.5),
                        mass, charge, fixed, temp_k: self.fields.ambient_temp_k, max_temp_k, overheated: false,
                    });
                    applied += 1;
                }
                "spawn_swarm" => {
                    let count = c["count"].as_u64().unwrap_or(20) as usize;
                    let radius = c["radius"].as_f64().unwrap_or(0.08) as f32;
                    let area = c["area"].as_f64().unwrap_or(1.7) as f32;
                    let y = c["y"].as_f64().unwrap_or(0.4) as f32;
                    let color = arr3(&c["color"], [0.35, 0.95, 0.85]);
                    let mass = c["mass"].as_f64().unwrap_or(0.06) as f32;
                    let charge = c["charge"].as_f64().unwrap_or(0.0) as f32;
                    self.spawn_swarm(count, radius, area, y, color, mass, charge);
                    self.arm.action_note = format!("Запустил {count} частиц в рабочую зону");
                    applied += 1;
                }
                "spring" => {
                    if let (Some(a), Some(b)) = (c["a"].as_str(), c["b"].as_str()) {
                        let k = c["k"].as_f64().unwrap_or(14.0) as f32;
                        let damp = c["damping"].as_f64().unwrap_or(0.8) as f32;
                        let rest = c["rest_len"].as_f64().map(|v| v as f32).unwrap_or_else(|| {
                            let pa = self.bodies.iter().find(|x| x.id == a).map(|x| x.pos).unwrap_or([0.0; 3]);
                            let pb = self.bodies.iter().find(|x| x.id == b).map(|x| x.pos).unwrap_or([0.5, 0.0, 0.0]);
                            ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt().max(0.1)
                        });
                        self.springs.push(LabSpring { a: a.into(), b: b.into(), rest_len: rest, k, damping: damp });
                        applied += 1;
                    }
                }
                "field" => {
                    if let Some(sa) = c["saw_active"].as_bool() { self.fields.saw_active = sa; }
                    if let Some(v) = c["saw_amp"].as_f64() { self.fields.saw_amp = (v as f32).clamp(0.0, 40.0); }
                    if let Some(v) = c["saw_freq"].as_f64() { self.fields.saw_freq = (v as f32).clamp(0.5, 12.0); }
                    if let Some(v) = c["viscosity"].as_f64() { self.fields.viscosity = (v as f32).clamp(0.0, 10.0); }
                    if let Some(v) = c["temp_k"].as_f64() { self.fields.ambient_temp_k = (v as f32).clamp(0.01, 2000.0); }
                    if c["magnetic_b"].is_array() { self.fields.magnetic_b = arr3(&c["magnetic_b"], [0.0; 3]); }
                    if c["electric_e"].is_array() { self.fields.electric_e = arr3(&c["electric_e"], [0.0; 3]); }
                    if let Some(g) = c["gravity"].as_f64() { self.fields.gravity = [0.0, -(g as f32), 0.0]; }
                    if let Some(d) = c["dipole"].as_f64().or_else(|| c["dipole_strength"].as_f64()) {
                        self.fields.dipole_strength = (d as f32).clamp(0.0, 8.0);
                    }
                    if let Some(co) = c["cohesion"].as_f64().or_else(|| c["cohesion_strength"].as_f64()) {
                        self.fields.cohesion_strength = (co as f32).clamp(0.0, 6.0);
                    }
                    if let Some(mt) = c["morph_target"].as_str().or_else(|| c["morph"].as_str()) {
                        self.fields.morph_target = mt.to_lowercase();
                    }
                    self.arm.action_note = "Настроил физические поля на стенде".to_string();
                    applied += 1;
                }
                "morph" => {
                    let shape = c["shape"].as_str().unwrap_or("ring").to_lowercase();
                    self.fields.morph_target = if shape == "none" || shape == "off" { String::new() } else { shape.clone() };
                    if let Some(d) = c["dipole"].as_f64() { self.fields.dipole_strength = (d as f32).clamp(0.0, 8.0); }
                    else if self.fields.dipole_strength < 0.1 { self.fields.dipole_strength = 1.6; }
                    if let Some(co) = c["cohesion"].as_f64() { self.fields.cohesion_strength = (co as f32).clamp(0.0, 6.0); }
                    else if self.fields.cohesion_strength < 0.1 { self.fields.cohesion_strength = 0.85; }
                    self.arm.action_note = if self.fields.morph_target.is_empty() {
                        "Отпустил градиент поля — материя снова течёт".to_string()
                    } else {
                        format!("Формирую самосборку материи по полю: {}", self.fields.morph_target)
                    };
                    applied += 1;
                }
                "laser" => {
                    self.fields.laser_active = c["active"].as_bool().unwrap_or(true);
                    if c["origin"].is_array() { self.fields.laser_origin = arr3(&c["origin"], [0.0, 2.2, 0.0]); }
                    if c["target"].is_array() { self.fields.laser_target = arr3(&c["target"], [0.0, 0.25, 0.0]); }
                    if let Some(p) = c["power"].as_f64() { self.fields.laser_power_w = (p as f32).clamp(0.0, 200.0); }
                    self.arm.target = self.fields.laser_origin;
                    self.arm.beam_active = self.fields.laser_active;
                    self.arm.beam_target = self.fields.laser_target;
                    self.arm.action_note = if self.fields.laser_active {
                        format!("Активировал луч ({:.0} Вт)", self.fields.laser_power_w)
                    } else { "Выключил лазер".to_string() };
                    applied += 1;
                }
                "arm" => {
                    if c["target"].is_array() { self.arm.target = arr3(&c["target"], [0.0, 1.5, 0.0]); }
                    if let Some(b) = c["beam"].as_bool() { self.arm.beam_active = b; }
                    if let Some(n) = c["note"].as_str() { self.arm.action_note = n.chars().take(90).collect(); }
                    applied += 1;
                }
                _ => {}
            }
        }
        for _ in 0..5 { self.step(0.05); }
        Ok(format!(
            "3D-верстак «{}»: выполнено {} действий | тел={}, макс.T={:.0} K, стабильность={:.0}%, перегревов={}.",
            self.title, applied, self.metrics.total_bodies, self.metrics.max_temp_k, self.metrics.trap_stability * 100.0, self.metrics.overheated_count
        ))
    }

    pub fn sensor_perception_line(&self) -> String {
        let morph = if self.fields.morph_target.is_empty() { "свободно".to_string() } else { format!("форма «{}»", self.fields.morph_target) };
        format!(
            "На моём 3D-верстаке сейчас: «{}» (среда: {}, тел: {}, макс.T={:.0} K, стабильность={:.0}%, перегревов={}, SAW={}, лазер={}, диполи={:.1}, материя: {}).",
            self.title, self.fields.env_name, self.metrics.total_bodies, self.metrics.max_temp_k,
            self.metrics.trap_stability * 100.0, self.metrics.overheated_count,
            if self.fields.saw_active { "вкл" } else { "выкл" },
            if self.fields.laser_active { "вкл" } else { "выкл" },
            self.fields.dipole_strength, morph
        )
    }

    pub fn frame_json(&self) -> Value {
        json!({
            "title": self.title,
            "bodies": self.bodies,
            "springs": self.springs,
            "fields": self.fields,
            "arm": self.arm,
            "metrics": self.metrics,
        })
    }
}

fn arr3(v: &Value, def: [f32; 3]) -> [f32; 3] {
    if let Some(a) = v.as_array() {
        if a.len() >= 3 {
            return [
                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                a[2].as_f64().unwrap_or(def[2] as f64) as f32,
            ];
        }
    }
    def
}

/// Extract optional `<lab>...</lab>` JSON command blocks from DualWeight's reply, returning `(clean_reply, Vec<json_blocks>)`.
pub fn extract_lab_commands(raw: &str) -> (String, Vec<String>) {
    let mut s = raw.to_string();
    let mut cmds = Vec::new();
    while let Some(start) = s.find("<lab>") {
        if let Some(rel_end) = s[start..].find("</lab>") {
            let body_start = start + "<lab>".len();
            let body_end = start + rel_end;
            let body = s[body_start..body_end].trim().to_string();
            if !body.is_empty() { cmds.push(body); }
            s.replace_range(start..(body_end + "</lab>".len()), "");
        } else {
            s.truncate(start);
            break;
        }
    }
    (s.trim().to_string(), cmds)
}