//! Run with: cargo run --release -p arena-env --example bench_rollout_spawn --locked
//! Compare identical late-game rollouts with and without the referee's event history.

use std::hint::black_box;
use std::mem::size_of_val;
use std::time::Instant;

use arena_env::{ArenaEnvConfig, ArenaRolloutPool, ArenaVecEnv, RolloutSpec};

fn main() -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| e.to_string())?;
    for record_events in [false, true] {
        let cfg = ArenaEnvConfig {
            record_events,
            track_kyoku_stats: false,
            stop_on_done: true,
            ..Default::default()
        };
        let mut env = ArenaVecEnv::new_with_seeds(&[42], cfg);
        // Fixed policy: pass every call, otherwise discard the first legal tile.
        let choose = |mask: &[bool]| {
            if mask[81] {
                81
            } else {
                mask.iter().position(|&legal| legal).unwrap_or(81) as u16
            }
        };
        for _ in 0..350 {
            let b = env.observe();
            let actions: Vec<_> = b
                .legal_mask
                .chunks_exact(b.action_space)
                .map(choose)
                .collect();
            env.step(&actions)?;
        }
        let b = env.observe();
        let root = env.clone_variant(0).ok_or("missing root")?;
        let row = b.rows.first().ok_or("match finished before benchmark")?;
        let root_action_id = choose(&b.legal_mask[..b.action_space]);
        let specs: Vec<_> = (0..128)
            .map(|seed| RolloutSpec {
                viewer_seat: row.seat,
                root_action_id,
                determinization_seed: seed,
                stop_at_kyoku_end: true,
            })
            .collect();
        let spawn = || pool.install(|| ArenaRolloutPool::spawn(&root, cfg, &specs));
        for _ in 0..5 {
            drop(black_box(spawn()?));
        }
        let mut samples = [0; 51];
        for elapsed in &mut samples {
            let start = Instant::now();
            drop(black_box(spawn()?));
            *elapsed = start.elapsed().as_micros();
        }
        samples.sort_unstable();
        println!(
            "events={} history_bytes={} branches={} spawn+drop p50={}us p90={}us",
            root.events().len(),
            size_of_val(root.events()) + size_of_val(root.event_words()),
            specs.len(),
            samples[25],
            samples[45],
        );
    }
    Ok(())
}
