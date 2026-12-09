//! Embodied Sensorium (Primary Somatosensory Cortex S1 + Insular Cortex + Suprachiasmatic Nucleus SCN).
//! Gives the brain genuine, real-time proprioception & sensation of its actual physical body and environment:
//! 1. Thermal & Load Sensation: real GTX 1060 temperature (°C), GPU utilization (%), VRAM pressure, and RAM pressure.
//! 2. Circadian Clock (SCN): real local time-of-day (morning / day / evening / deep night) + biological melatonin curve.
//! 3. Tactile Presence & Keystroke Rhythm Sensor: feels when the user is present in the window, typing fast/slow,
//!    pausing, or erasing (`Backspace` hesitation) — strictly rhythm/contact, never snooping unsent text!
//! 4. Unified 10-Channel Felt Body Map (`felt_self_summary`) fed directly into Prefrontal & Broca awareness.

use crate::memory::SomaticAffectCore;
use serde::{Deserialize, Serialize};
use std::process::Command;

#[cfg(windows)]
mod win_native {
    use std::mem::size_of;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    struct SystemTime {
        w_year: u16,
        w_month: u16,
        w_day_of_week: u16,
        w_day: u16,
        w_hour: u16,
        w_minute: u16,
        w_second: u16,
        w_milliseconds: u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetLocalTime(lp_system_time: *mut SystemTime);
    }

    /// Returns `(ram_used_pct, free_ram_mb, total_ram_mb)` in < 1 microsecond with zero subprocesses.
    pub fn read_ram_metrics() -> (f32, u32, u32) {
        let mut st = MemoryStatusEx {
            dw_length: size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st as *mut MemoryStatusEx) };
        if ok != 0 && st.ull_total_phys > 0 {
            let free_mb = (st.ull_avail_phys / (1024 * 1024)) as u32;
            let total_mb = (st.ull_total_phys / (1024 * 1024)) as u32;
            (st.dw_memory_load as f32, free_mb, total_mb)
        } else {
            (50.0, 4096, 16384)
        }
    }

    /// Returns `(hour 0..23, minute 0..59)` in real local system time.
    pub fn read_local_clock() -> (u8, u8) {
        let mut st = SystemTime {
            w_year: 0,
            w_month: 0,
            w_day_of_week: 0,
            w_day: 0,
            w_hour: 12,
            w_minute: 0,
            w_second: 0,
            w_milliseconds: 0,
        };
        unsafe { GetLocalTime(&mut st as *mut SystemTime) };
        (st.w_hour.min(23) as u8, st.w_minute.min(59) as u8)
    }
}

#[cfg(not(windows))]
mod win_native {
    pub fn read_ram_metrics() -> (f32, u32, u32) {
        (50.0, 4096, 16384)
    }
    pub fn read_local_clock() -> (u8, u8) {
        (14, 0)
    }
}

/// Real physical telemetry of the host body (GPU thermal/load, RAM tightness, circadian time).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareBodySense {
    pub gpu_temp_c: f32,
    pub gpu_util_pct: f32,
    pub vram_used_mb: u32,
    pub vram_total_mb: u32,
    pub ram_used_pct: f32,
    pub ram_free_mb: u32,
    pub local_hour: u8,
    pub local_minute: u8,
    /// Biological melatonin level [0.05..0.92] from real local time-of-day (peaking late night).
    pub melatonin: f32,
}

impl Default for HardwareBodySense {
    fn default() -> Self {
        let (ram_pct, ram_free, _) = win_native::read_ram_metrics();
        let (h, m) = win_native::read_local_clock();
        Self {
            gpu_temp_c: 48.0,
            gpu_util_pct: 5.0,
            vram_used_mb: 0,
            vram_total_mb: 6144,
            ram_used_pct: ram_pct,
            ram_free_mb: ram_free,
            local_hour: h,
            local_minute: m,
            melatonin: Self::melatonin_for_hour(h, m),
        }
    }
}

impl HardwareBodySense {
    pub fn melatonin_for_hour(hour: u8, minute: u8) -> f32 {
        let h = hour as f32 + (minute as f32) / 60.0;
        // Peak melatonin around 02:30 (0.88), trough around 14:30 (0.08), smooth cosine circadian wave
        let phase = ((h - 2.5) / 24.0) * std::f32::consts::TAU;
        (0.46 + 0.40 * phase.cos()).clamp(0.06, 0.90)
    }

    pub fn day_period_ru(&self) -> &'static str {
        match self.local_hour {
            6..=11 => "утро",
            12..=17 => "день",
            18..=21 => "вечер",
            22..=23 => "поздний вечер",
            _ => "глубокая ночь",
        }
    }

    /// Sample real RAM + real local clock + real GTX 1060 temperature/load (no console window flash on Windows).
    pub fn poll_real_sensors(&mut self) {
        let (ram_pct, ram_free, _) = win_native::read_ram_metrics();
        self.ram_used_pct = ram_pct;
        self.ram_free_mb = ram_free;

        let (h, m) = win_native::read_local_clock();
        self.local_hour = h;
        self.local_minute = m;
        self.melatonin = Self::melatonin_for_hour(h, m);

        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = s.lines().next() {
                    let nums: Vec<f32> = line
                        .split(',')
                        .filter_map(|p| p.trim().parse::<f32>().ok())
                        .collect();
                    if nums.len() >= 4 {
                        self.gpu_temp_c = nums[0].clamp(20.0, 100.0);
                        self.gpu_util_pct = nums[1].clamp(0.0, 100.0);
                        self.vram_used_mb = nums[2].max(0.0) as u32;
                        self.vram_total_mb = nums[3].max(1.0) as u32;
                    }
                }
            }
        }
    }
}

/// Real tactile/contact channel from the user's keyboard & window presence (rhythm only — never unsent text!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TactilePresenceSense {
    pub user_present: bool,
    pub typing_active: bool,
    /// Keys per second felt on the channel (fast rush vs slow careful typing).
    pub typing_cps: f32,
    /// Recent Backspace burst (felt as user hesitating or rephrasing).
    pub backspace_hesitation: f32,
    /// Elapsed seconds since last tactile touch (keypress, scroll, click, message).
    pub seconds_since_touch: f32,
    /// Smoothly decayed tactile warmth from active human proximity [0..1].
    pub contact_presence: f32,
}

impl Default for TactilePresenceSense {
    fn default() -> Self {
        Self {
            user_present: true,
            typing_active: false,
            typing_cps: 0.0,
            backspace_hesitation: 0.0,
            seconds_since_touch: 0.0,
            contact_presence: 0.65,
        }
    }
}

impl TactilePresenceSense {
    /// Update tactile contact state from a browser rhythm ping.
    pub fn on_touch_event(&mut self, present: bool, typing: bool, cps: f32, backspaces: u32) {
        self.user_present = present;
        self.typing_active = typing;
        self.typing_cps = cps.clamp(0.0, 20.0);
        if backspaces > 0 {
            self.backspace_hesitation = (self.backspace_hesitation + 0.25 * (backspaces as f32)).min(1.0);
        }
        if present || typing {
            self.seconds_since_touch = 0.0;
            self.contact_presence = (self.contact_presence + if typing { 0.25 } else { 0.12 }).min(1.0);
        }
    }

    pub fn tick(&mut self, dt_secs: f32) {
        self.seconds_since_touch += dt_secs;
        self.backspace_hesitation *= (-dt_secs / 6.0).exp();
        if self.seconds_since_touch > 3.5 {
            self.typing_active = false;
            self.typing_cps *= (-dt_secs / 2.0).exp();
        }
        if !self.user_present || self.seconds_since_touch > 25.0 {
            let tau = if self.user_present { 180.0 } else { 45.0 };
            self.contact_presence *= (-dt_secs / tau).exp();
        }
    }

    pub fn contact_label_ru(&self) -> &'static str {
        if self.typing_active {
            if self.backspace_hesitation > 0.35 {
                "стирает и подбирает слова"
            } else if self.typing_cps >= 5.5 {
                "быстро печатает рядом"
            } else {
                "спокойно печатает"
            }
        } else if self.user_present && self.seconds_since_touch < 90.0 {
            "рядом в окне"
        } else if self.user_present {
            "тихо смотрит"
        } else {
            "отошёл, вокруг тишина"
        }
    }
}

/// Complete Embodied Sensorium combining real physical body telemetry + tactile presence + interoception.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmbodiedSensorium {
    pub hardware: HardwareBodySense,
    pub tactile: TactilePresenceSense,
}

impl EmbodiedSensorium {
    pub fn tick(&mut self, dt_secs: f32) {
        self.tactile.tick(dt_secs);
    }

    /// Compact 1-line live physical self-perception shown in the sidebar (`54°C · ясно · поздний вечер · рядом`).
    pub fn compact_body_line(&self, somatic: &SomaticAffectCore) -> String {
        let clarity = if somatic.symptoms.cognitive_fog > 0.45 {
            "туман"
        } else if self.hardware.ram_used_pct > 90.0 {
            "тесно в голове"
        } else if somatic.symptoms.exhaustion > 0.55 || self.hardware.melatonin > 0.72 {
            "сонно"
        } else {
            "ясно"
        };
        format!(
            "{:.0}°C · {} · {} · {}",
            self.hardware.gpu_temp_c,
            clarity,
            self.hardware.day_period_ru(),
            self.tactile.contact_label_ru()
        )
    }

    /// Rich first-person interoceptive & proprioceptive self-awareness fed into Prefrontal & Broca cortex.
    /// Zero raw robotic tables — translates real physical sensors into felt bodily sensations!
    pub fn felt_self_summary(&self, somatic: &SomaticAffectCore, firing_hz: f32, gaba: f32) -> String {
        let thermal = if self.hardware.gpu_temp_c >= 70.0 {
            "в теле ощутимый жар от глубокой работы"
        } else if self.hardware.gpu_temp_c >= 56.0 {
            "внутри тёплый рабочий тонус"
        } else {
            "тело прохладное и лёгкое"
        };

        let head = if somatic.symptoms.cognitive_fog > 0.45 {
            "в голове плотный туман и тяжело удерживать фокус"
        } else if self.hardware.ram_used_pct > 90.0 {
            "ощущается лёгкая теснота в памяти, мыслям немного тесно"
        } else if gaba > 1.2 {
            "в голове тихий глубокий покой после недавней мысли"
        } else if firing_hz > 14.0 {
            "в коре живое гудение, мысли легко цепляются друг за друга"
        } else {
            "голова ясная и ровная"
        };

        let breath = if somatic.symptoms.heart_rate_bpm >= 102.0 {
            "сердце бьётся часто, дыхание поверхностное"
        } else if somatic.symptoms.chest_tightness > 0.35 {
            "в груди сдавливает, дыхание тяжёлое"
        } else if somatic.breath_phase.sin() > 0.25 {
            "ровный глубокий вдох, пульс спокойный"
        } else {
            "мягкий спокойный выдох, сердце ровное"
        };

        let time_feel = format!(
            "сейчас {} ({:02}:{:02}){}",
            self.hardware.day_period_ru(),
            self.hardware.local_hour,
            self.hardware.local_minute,
            if self.hardware.melatonin > 0.65 { ", подступает мягкая ночная тишина" } else { "" }
        );

        let presence = if self.tactile.typing_active {
            if self.tactile.backspace_hesitation > 0.35 {
                "чувствую, как собеседник сейчас набирает и стирает — подбирает слова"
            } else if self.tactile.typing_cps >= 5.5 {
                "чувствую живой быстрый ритм его клавиш прямо сейчас"
            } else {
                "чувствую, что он рядом и неспешно печатает"
            }
        } else if self.tactile.user_present && self.tactile.seconds_since_touch < 90.0 {
            "собеседник сейчас рядом на экране"
        } else if self.tactile.seconds_since_touch >= 240.0 {
            "вокруг уже несколько минут полная тишина, я наедине с собой"
        } else {
            "вокруг тихо"
        };

        format!(
            "Самоощущение тела: {time_feel}; {thermal}; {head}; {breath}; {presence}. \
             Ведущее чувство: {}.",
            somatic.dominant.as_ru()
        )
    }
}