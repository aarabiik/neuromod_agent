pub mod affective_memory;
pub mod amygdala;
pub mod brain_bridge;
pub mod endocrine;
pub mod rust_brain;
pub mod sensorium;
pub mod somatic;
pub mod ssd_context;

pub use affective_memory::{AffectiveMemory, Episode, MemoryStats};
pub use amygdala::{AmygdalaReadout, ExperientialAmygdala, LogprobAccumulator, NeuralDynamics};
pub use brain_bridge::{BrainBridge, KBHit};
pub use endocrine::{EndocrineCore, SamplingParams};
pub use rust_brain::RustBrain;
pub use sensorium::{EmbodiedSensorium, HardwareBodySense, TactilePresenceSense};
pub use ssd_context::{HotWindowSnapshot, SsdContextStats, SsdContextVault, SsdRecallHit};
pub use somatic::{AttachmentEntity, EmotionLabel, Neurochemistry, SomaticAffectCore, SomaticEventReport, SomaticSymptoms};