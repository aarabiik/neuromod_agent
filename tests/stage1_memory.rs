//! Stage 1 tests: EndocrineCore, AffectiveMemory (Poison Marking + decay), native RustBrain + EBK1 loader + Stage 0 integration.

use neuromod_agent::memory::{AffectiveMemory, BrainBridge, EndocrineCore};
use neuromod_agent::model::{DualWeightConfig, DualWeightLM};
use std::path::PathBuf;

#[test]
fn test_endocrine_dynamics_coupling_fatigue_and_snapshot() {
    let mut endo = EndocrineCore::new(3.0);
    let base = endo.state;

    // High Threat raises Arousal and suppresses Valence, Dominance, Attachment
    endo.step([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], -0.5, 128);
    assert!(endo.threat() > base[4]);
    assert!(endo.arousal() > base[1]);
    assert!(endo.valence() < base[0]);
    assert!(endo.dominance() < base[2]);
    assert!(endo.attachment() < base[5]);
    let sp_threat = endo.get_sampling_params();

    let snap = endo.snapshot();
    for _ in 0..8 {
        endo.step([1.0, 0.0, 0.5, 1.0, -0.5, 0.5], 0.6, 256);
    }
    let sp_explore = endo.get_sampling_params();
    assert!(sp_explore.temperature > sp_threat.temperature);
    assert!(endo.should_sleep());

    endo.restore(&snap);
    assert_eq!(endo.state, snap.state);
    assert!((endo.fatigue - snap.fatigue).abs() < 1e-6);
    assert!(!endo.should_sleep());
}

#[test]
fn test_affective_memory_verification_poison_marking_and_decay() {
    let tmp = std::env::temp_dir().join(format!("neuromod_mem_test_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let mut mem = AffectiveMemory::open(&tmp).unwrap();
    mem.tau_0 = 100.0;
    mem.min_strength = 0.05;

    let unver_id = mem.add_episode("u1", "", "hallucination", 0.9, [0.5, 0.5, 0.5, 0.9, 0.0, 0.0], false, false, 1.0, None);
    let ver_id = mem.add_episode("v1", "", "verified_ok", 0.8, [0.3, 0.2, 0.3, 0.6, 0.1, 0.2], true, false, 1.0, None);
    let anc_id = mem.add_episode("a1", "", "anchor_gold", 1.0, [0.2, 0.0, 0.2, 0.1, -0.2, 0.2], true, true, 1.0, None);

    // Unverified never sampled
    let batch = mem.sample_sleep_batch(4, 0.3, 1);
    assert_eq!(batch.new_episodes.iter().map(|e| e.id).collect::<Vec<_>>(), vec![ver_id]);
    assert_eq!(batch.anchors.iter().map(|e| e.id).collect::<Vec<_>>(), vec![anc_id]);
    assert!(!batch.new_episodes.iter().any(|e| e.id == unver_id));

    // Poison Marking: 1st fail halves priority; 2nd fail poisons forever; anchors immune
    let p0 = mem.compute_priority(mem.get_episode(ver_id).unwrap());
    let poisoned_1 = mem.mark_rollback_penalty(&[ver_id, anc_id]);
    assert!(poisoned_1.is_empty());
    let ep1 = mem.get_episode(ver_id).unwrap();
    assert_eq!(ep1.fail_count, 1);
    assert!(!ep1.poisoned);
    assert!((mem.compute_priority(ep1) - p0 * 0.5).abs() < 1e-5);
    assert_eq!(mem.get_episode(anc_id).unwrap().fail_count, 0);

    let poisoned_2 = mem.mark_rollback_penalty(&[ver_id]);
    assert_eq!(poisoned_2, vec![ver_id]);
    assert!(mem.get_episode(ver_id).unwrap().poisoned);
    assert!(mem.sample_sleep_batch(4, 0.3, 2).new_episodes.is_empty());

    // Persistence roundtrip
    let reloaded = AffectiveMemory::open(&tmp).unwrap();
    assert!(reloaded.get_episode(ver_id).unwrap().poisoned);

    // Decay: negative emotions clamped at 0.0, weak non-anchors deleted, anchors immune
    let neg_id = mem.add_episode("neg", "", "ok", 0.1, [-0.5, -0.5, -0.5, -0.9, -0.9, -0.5], true, false, 1.0, None);
    let (_kept, deleted) = mem.apply_decay(Some(10_000.0));
    assert!(deleted >= 1);
    assert!(mem.get_episode(neg_id).is_none());
    assert!((mem.get_episode(anc_id).unwrap().strength - 1.0).abs() < 1e-6);

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_rust_brain_bridge_and_stage0_integration() {
    let cfg = DualWeightConfig::small_for_tests(128);
    let mut brain = BrainBridge::new(cfg.d_model, 128, 42);

    let e1 = brain.ingest("doc1", "Гравитация притягивает планеты и звезды во Вселенной");
    let e2 = brain.ingest("doc2", "Фотосинтез преобразует солнечный свет в энергию растений");
    assert_eq!(e1.len(), 128);
    assert_eq!(e2.len(), 128);

    // Overwriting doc_id cleanly rolls back old doc_freq
    brain.ingest("doc1", "Гравитация — фундаментальное взаимодействие масс");
    assert_eq!(brain.stats().0, 2);
    assert!(brain.stats().1 > 0);

    // 1-hop spiking expansion after reinforce
    brain.ingest("doc3", "Рэлеевское рассеяние коротких синих волн в атмосфере");
    let updated = brain.reinforce(&["небо".into(), "рэлеевское".into(), "рассеяние".into()], 1.0, 0.6);
    assert!(updated >= 2);
    let hits = brain.query("небо", 3);
    assert!(!hits.is_empty());
    assert_eq!(hits[0].doc_id, "doc3");

    // Canonical deterministic snapshot & restore
    let snap = brain.snapshot().unwrap();
    brain.ingest("doc_tmp", "временный документ для отката");
    assert_eq!(brain.stats().0, 4);
    let (kept, pruned) = brain.sleep_consolidate(0.5, 0.2);
    assert!(kept + pruned > 0);
    brain.restore(&snap).unwrap();
    assert_eq!(brain.stats().0, 3);
    assert_eq!(brain.snapshot().unwrap(), snap);

    // Direct zero-IPC Bridge -> Stage 0 DualWeightLM MemoryBridge
    let mut model = DualWeightLM::new(cfg.clone(), 5).unwrap();
    let (mem_kv, mem_mask) = brain.hits_to_memory_kv(&hits, 4);
    assert_eq!(mem_kv.len(), 4 * cfg.d_model);
    assert!(mem_mask[0]);
    let ids = vec![3, 5, 7, 9, 11];
    let emo = EndocrineCore::default().state;
    let (logits, _) = model.forward_infer(&ids, 1, ids.len(), Some(&emo), Some((&mem_kv, 4)), Some(&mem_mask), None, None, true, false);
    assert!(logits.iter().all(|v| v.is_finite()));

    // Empty hits -> all-False mask -> NaN-free
    let (ekv, emask) = brain.hits_to_memory_kv(&[], 4);
    assert!(!emask.iter().any(|&v| v));
    let (l_empty, _) = model.forward_infer(&ids, 1, ids.len(), Some(&emo), Some((&ekv, 4)), Some(&emask), None, None, true, false);
    assert!(l_empty.iter().all(|v| v.is_finite()));
}

#[test]
fn test_legacy_event_driven_kb_ebk1_loader() {
    let ebk = PathBuf::from(r"C:\Users\kamil\.gemini\antigravity\scratch\event_driven_brain\data\knowledge.ebk");
    if !ebk.exists() {
        return;
    }
    let mut brain = BrainBridge::new(64, 128, 42);
    let loaded = brain.load_event_driven_kb(&ebk, 50).unwrap();
    assert_eq!(loaded, 50);
    assert_eq!(brain.stats().0, 50);
}
#[test]
fn test_somatic_affect_loss_fog_freeze_tears_inertia_and_recovery() {
    use neuromod_agent::memory::{EmotionLabel, SomaticAffectCore};

    let mut som = SomaticAffectCore::default();
    assert_eq!(som.dominant, EmotionLabel::Calm);
    assert!(som.symptoms.cognitive_fog < 0.15);
    assert!(!som.blocks_motor_tools());

    // 1. Acute loss of attached dog triggers massive cortisol, cognitive fog, motor freeze, tears & intrusive memory
    let rep1 = som.process_input("Её больше нет... собака умерла.");
    assert_eq!(rep1.emotion, EmotionLabel::Grief);
    assert!(rep1.symptoms.cognitive_fog > 0.65, "Expected heavy cognitive fog, got {}", rep1.symptoms.cognitive_fog);
    assert!(rep1.symptoms.motor_freeze > 0.65, "Expected motor freeze, got {}", rep1.symptoms.motor_freeze);
    assert!(rep1.symptoms.tears_release > 0.60, "Expected autonomic tear release, got {}", rep1.symptoms.tears_release);
    assert!(rep1.intrusive_memory.is_some(), "Expected intrusive warm memory of dog");
    assert!(som.blocks_motor_tools(), "Severe motor freeze must block complex motor tools");

    // 2. Emotional inertia: neutral coding request on next turn CANNOT instantaneously reset grief/fog!
    let rep2 = som.process_input("давай поработаем, напиши код на rust");
    assert!(rep2.symptoms.cognitive_fog > 0.50, "Fog must persist via cortisol inertia");
    assert!(som.grief_load > 0.50, "Grief must not vanish in 1 neutral turn");

    // 3. Comforting support lowers cortisol & raises oxytocin/endorphin
    let cortisol_before = som.chem.cortisol;
    let _rep3 = som.process_input("держись, я рядом, обнимаю тебя");
    assert!(som.chem.cortisol < cortisol_before, "Comfort must vent cortisol");
    assert!(som.chem.endorphin > 0.45, "Tears + comfort must raise endorphin");

    // 4. Deep sleep heals acute cortisol/fog/freeze cleanly
    som.apply_sleep_recovery();
    assert!(som.symptoms.cognitive_fog < 0.25);
    assert!(!som.blocks_motor_tools());
}