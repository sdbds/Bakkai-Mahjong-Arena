use crate::{observation::PublicObservation, schema::*};

#[derive(Clone, Debug)]
pub struct Inventory {
    unknown: [u8; 34],
    unknown_red: [u8; 3],
    slots: [u8; 3],
    total: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CountSupport {
    pub min: usize,
    pub max: usize,
}

#[derive(Clone, Debug)]
pub struct InventoryBaseline {
    pub count: Vec<Vec<[f64; 5]>>,
    pub legal_ron: Vec<[Option<f64>; 3]>,
}

pub fn baseline(
    observation: &crate::observation::ValidatedObservation,
) -> Result<InventoryBaseline> {
    let mut count = vec![vec![[0.; 5]; 34]; 3];
    for (j, row) in count.iter_mut().enumerate() {
        for (t, p) in row.iter_mut().enumerate() {
            *p = observation.inventory().b0(j, TileType::new(t as u8)?)?;
        }
    }
    let legal_ron = observation
        .public()
        .candidates
        .iter()
        .map(|candidate| {
            std::array::from_fn(|j| {
                if observation.public().seats[j + 1]
                    .discards
                    .iter()
                    .any(|d| d.face.tile_type() == candidate.face.tile_type())
                {
                    Some(0.)
                } else {
                    None
                }
            })
        })
        .collect();
    Ok(InventoryBaseline { count, legal_ron })
}

impl Inventory {
    pub fn new(
        unknown: [u8; 34],
        unknown_red: [u8; 3],
        slots: [u8; 3],
        hidden_wall_slots: u16,
    ) -> Result<Self> {
        require(unknown.iter().all(|&n| n <= 4), "tile capacity exceeded")?;
        for s in 0..3 {
            require(
                unknown_red[s] <= 1
                    && unknown_red[s] <= unknown[[4, 13, 22][s]]
                    && unknown[[4, 13, 22][s]] - unknown_red[s] <= 3,
                "red inventory invalid",
            )?;
        }
        require(
            slots.iter().all(|&n| n <= 13),
            "opponent slot count invalid",
        )?;
        let total: u16 = unknown.iter().map(|&n| u16::from(n)).sum();
        let hand_slots: u16 = slots.iter().map(|&n| u16::from(n)).sum();
        require(
            total >= hand_slots,
            "unknown inventory cannot fill all three opponents",
        )?;
        require(
            total == hand_slots + hidden_wall_slots,
            "unknown wall/dead-wall accounting mismatch",
        )?;
        Ok(Self {
            unknown,
            unknown_red,
            slots,
            total,
        })
    }

    pub fn from_public(p: &PublicObservation) -> Result<Self> {
        let mut known = [0u8; 34];
        let mut red = [0u8; 3];
        let mut faces = [0u8; 37];
        let mut add = |f: TileFace| -> Result<()> {
            let t = f.tile_type().index();
            known[t] = known[t]
                .checked_add(1)
                .ok_or_else(|| CacheError("inventory overflow".into()))?;
            require(known[t] <= 4, "public inventory exceeds tile capacity")?;
            faces[f.index()] += 1;
            require(
                faces[f.index()]
                    <= if f.red_suit().is_some() {
                        1
                    } else if [4, 13, 22].contains(&t) {
                        3
                    } else {
                        4
                    },
                "public face capacity exceeded",
            )?;
            if let Some(s) = f.red_suit() {
                red[s] += 1;
                require(red[s] <= 1, "duplicate red tile")?;
            }
            Ok(())
        };
        for &f in &p.own_hand {
            add(f)?;
        }
        for seat in &p.seats {
            for d in &seat.discards {
                if !d.claimed {
                    add(d.face)?;
                }
            }
            for m in &seat.melds {
                for &f in &m.tiles {
                    add(f)?;
                }
            }
        }
        for &f in &p.dora_indicators {
            add(f)?;
        }
        if let Some((_, extra_faces)) = p.pending_kan_new_faces()? {
            for f in extra_faces {
                add(f)?;
            }
        }
        Self::new(
            known.map(|n| 4 - n),
            red.map(|n| 1 - n),
            [
                p.seats[1].concealed_slots,
                p.seats[2].concealed_slots,
                p.seats[3].concealed_slots,
            ],
            u16::from(p.live_wall_remaining) + u16::from(p.unseen_dead_wall_slots),
        )
    }

    pub fn unknown(&self) -> &[u8; 34] {
        &self.unknown
    }
    pub fn unknown_red(&self) -> &[u8; 3] {
        &self.unknown_red
    }
    pub fn slots(&self) -> &[u8; 3] {
        &self.slots
    }
    pub fn total(&self) -> u16 {
        self.total
    }

    pub fn support(&self, opponent: usize, tile: TileType) -> Result<CountSupport> {
        require(opponent < 3, "opponent index outside domain")?;
        let n = usize::from(self.slots[opponent]);
        let u = usize::from(self.unknown[tile.index()]);
        let m = usize::from(self.total);
        let support = CountSupport {
            min: n.saturating_sub(m - u),
            max: n.min(u).min(4),
        };
        require(support.min <= support.max, "empty count support")?;
        Ok(support)
    }

    pub fn b0(&self, opponent: usize, tile: TileType) -> Result<[f64; 5]> {
        let support = self.support(opponent, tile)?;
        let n = usize::from(self.slots[opponent]);
        let u = usize::from(self.unknown[tile.index()]);
        let m = usize::from(self.total);
        let mut logits = [0.; 5];
        for (k, v) in logits
            .iter_mut()
            .enumerate()
            .take(support.max + 1)
            .skip(support.min)
        {
            *v = log_choose(u, k) + log_choose(m - u, n - k) - log_choose(m, n);
        }
        masked_softmax(logits, support)
    }
}

fn log_choose(n: usize, k: usize) -> f64 {
    (1..=k.min(n - k))
        .map(|i| ((n + 1 - i) as f64).ln() - (i as f64).ln())
        .sum()
}

pub fn masked_softmax(logits: [f64; 5], support: CountSupport) -> Result<[f64; 5]> {
    require(
        support.min <= support.max && support.max < 5,
        "empty/invalid count support",
    )?;
    require(
        logits.iter().all(|x| x.is_finite()),
        "nonfinite count logits",
    )?;
    let mut p = [0.; 5];
    if support.min == support.max {
        p[support.min] = 1.;
        return Ok(p);
    }
    let max = logits[support.min..=support.max]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for k in support.min..=support.max {
        p[k] = (logits[k] - max).exp();
    }
    let sum: f64 = p.iter().sum();
    for x in &mut p {
        *x /= sum;
    }
    Ok(p)
}
