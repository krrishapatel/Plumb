//! Picking the next token from the model's logits.
//!
//! The model outputs one score (logit) per vocabulary entry. Sampling turns
//! those into a choice:
//!
//!   greedy        always take the highest score. Deterministic, but tends
//!                 to repeat itself in long text.
//!   temperature   divide logits by T before softmax. T < 1 sharpens the
//!                 distribution toward the top choices, T > 1 flattens it.
//!   top-k         only keep the k highest-scoring tokens.
//!   top-p         keep the smallest set of top tokens whose probabilities
//!                 add up to at least p ("nucleus sampling"). Adapts to how
//!                 sure the model is: one token if it is confident, many if
//!                 it is not.
//!
//!   repetition    divide the logit of every token already in the text by
//!   penalty       a factor (or multiply it, if the logit is negative), so
//!                 the model is less likely to loop. Qwen's recommended
//!                 setting is 1.1. Hugging Face applies it even in greedy
//!                 mode, which is easy to miss when comparing outputs.
//!
//! Steps apply in the order repetition penalty, temperature, top-k, top-p,
//! the same order Hugging Face uses.

/// A small, fast, seeded random number generator (SplitMix64). Same seed,
/// same sequence, so sampled outputs can be reproduced exactly.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    /// The whole state, so a training run can save it and carry on later
    /// with the same sequence (`Rng::new(state)` restores it).
    pub fn state(&self) -> u64 {
        self.0
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub struct Sampler {
    pub repetition_penalty: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng: Rng,
}

impl Sampler {
    /// temperature 0 means greedy. top_k 0 and top_p 1.0 mean "off".
    /// The repetition penalty starts at 1.0 (off); set the field to change it.
    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Sampler {
            repetition_penalty: 1.0,
            temperature,
            top_k,
            top_p,
            rng: Rng::new(seed),
        }
    }

    pub fn greedy() -> Self {
        Self::new(0.0, 0, 1.0, 0)
    }

    /// True if `sample` is deterministic (always the top logit after the
    /// repetition penalty), which speculative decoding needs.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Choose the next token. `history` is every token so far (prompt and
    /// generated); it is only used by the repetition penalty.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let mut penalized;
        let logits = if self.repetition_penalty != 1.0 {
            penalized = logits.to_vec();
            let mut seen = std::collections::HashSet::new();
            for &id in history {
                if seen.insert(id) {
                    let l = &mut penalized[id as usize];
                    *l = if *l > 0.0 {
                        *l / self.repetition_penalty
                    } else {
                        *l * self.repetition_penalty
                    };
                }
            }
            &penalized[..]
        } else {
            logits
        };
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        let probs = self.probabilities(logits);
        // Walk the cumulative distribution until it passes a random point.
        let r = self.rng.next_f32();
        let mut acc = 0.0;
        for &(id, p) in &probs {
            acc += p;
            if r < acc {
                return id;
            }
        }
        probs.last().unwrap().0
    }

    /// The candidate tokens after temperature, top-k and top-p, with their
    /// probabilities renormalized to sum to 1, highest first.
    pub fn probabilities(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let mut cands: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if self.top_k > 0 {
            cands.truncate(self.top_k);
        }

        let max = cands[0].1;
        let mut sum = 0.0f64;
        for c in cands.iter_mut() {
            c.1 = ((c.1 - max) / self.temperature).exp();
            sum += c.1 as f64;
        }
        for c in cands.iter_mut() {
            c.1 = (c.1 as f64 / sum) as f32;
        }

        if self.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = cands.len();
            for (i, c) in cands.iter().enumerate() {
                acc += c.1;
                if acc >= self.top_p {
                    keep = i + 1;
                    break;
                }
            }
            cands.truncate(keep);
            let total: f32 = cands.iter().map(|c| c.1).sum();
            for c in cands.iter_mut() {
                c.1 /= total;
            }
        }
        cands
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_the_max() {
        assert_eq!(Sampler::greedy().sample(&[0.1, 3.0, -1.0, 2.9], &[]), 1);
    }

    #[test]
    fn top_k_and_top_p_cut_the_tail() {
        let logits = [4.0, 3.0, 2.0, 1.0, 0.0];
        let s = Sampler::new(1.0, 2, 1.0, 0);
        let p = s.probabilities(&logits);
        assert_eq!(p.iter().map(|c| c.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((p.iter().map(|c| c.1).sum::<f32>() - 1.0).abs() < 1e-6);

        // Softmax of [4,3,2,1,0] is about [0.64, 0.24, 0.09, 0.03, 0.01].
        // top_p 0.8 needs the first two (0.64 + 0.24 = 0.88).
        let s = Sampler::new(1.0, 0, 0.8, 0);
        assert_eq!(s.probabilities(&logits).len(), 2);
    }

    #[test]
    fn low_temperature_approaches_greedy_and_frequencies_match_probabilities() {
        let logits = [1.0, 2.0, 0.5];
        let mut cold = Sampler::new(0.01, 0, 1.0, 7);
        assert!((0..200).all(|_| cold.sample(&logits, &[]) == 1));

        let mut s = Sampler::new(1.0, 0, 1.0, 42);
        let probs = s.probabilities(&logits);
        let n = 100_000;
        let mut counts = [0usize; 3];
        for _ in 0..n {
            counts[s.sample(&logits, &[]) as usize] += 1;
        }
        for (id, p) in probs {
            let freq = counts[id as usize] as f32 / n as f32;
            assert!((freq - p).abs() < 0.01, "token {id}: freq {freq} vs p {p}");
        }
    }

    #[test]
    fn repetition_penalty_pushes_seen_tokens_down() {
        let mut s = Sampler::greedy();
        s.repetition_penalty = 2.0;
        // Token 1 leads, but it was already used: 3.0 / 2 = 1.5 < 2.0.
        assert_eq!(s.sample(&[0.0, 3.0, 2.0], &[1, 1]), 2);
        // Negative logits get multiplied, which also pushes them down.
        assert_eq!(s.sample(&[-1.0, -1.5, -3.0], &[0]), 1);
    }

    #[test]
    fn same_seed_same_choices() {
        let logits: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        let run = |seed| {
            let mut s = Sampler::new(0.8, 20, 0.95, seed);
            (0..20).map(|_| s.sample(&logits, &[])).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }
}
