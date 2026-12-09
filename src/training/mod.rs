pub mod affective_dialogues_ru;
pub mod chat_trainer;
pub mod corpus;
pub mod creative_dialogues_ru;
pub mod dialogues_ru;
pub mod dual_checkpoint;
pub mod ewc;
pub mod ontogenesis;
pub mod physics_curriculum;
pub mod physics_fetcher;
pub mod python_corpus;
pub mod stem_trainer;

pub use chat_trainer::{load_saved_model_config, pick_memory_for_query, run_full_chat_training, ChatTrainConfig};
pub use dual_checkpoint::{CheckpointRecord, DualCheckpointManager};
pub use ewc::EWCState;
pub use ontogenesis::{run_ontogenesis, OntogenesisConfig, OntogenesisReport};
pub use stem_trainer::{run_stem_exam, run_stem_training, StemTrainConfig};