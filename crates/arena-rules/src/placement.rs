//! Placement points (順位点) for the final standings, shown on the final result screen: the score over the return
//! line in thousands, plus the uma for the rank, plus the oka (the return line over the start, from every seat) for
//! first place. Written in tenths of a point so the record stays integral (+45.3 is 453).
//!
//! The engine has no uma or oka of its own; these are the defaults until the rule profiles carry them: four
//! players start on 25,000 with a 30,000 return and +20/+10/−10/−20; three players start on 35,000 with a 40,000
//! return and +20/0/−20.

pub struct Placement {
    pub start: i64,
    pub back: i64,
    pub uma: &'static [i64],
}

pub const YONMA: Placement = Placement {
    start: 25_000,
    back: 30_000,
    uma: &[20, 10, -10, -20],
};
pub const SANMA: Placement = Placement {
    start: 35_000,
    back: 40_000,
    uma: &[20, 0, -20],
};

impl Placement {
    pub fn for_seats(seats: usize) -> Option<&'static Placement> {
        match seats {
            4 => Some(&YONMA),
            3 => Some(&SANMA),
            _ => None,
        }
    }

    /// Each seat's placement points in tenths, from its final score and its rank (1 = first). None when the
    /// standings are not one rank per seat.
    pub fn tenths(&self, scores: &[i32], ranks: &[u8]) -> Option<Vec<i64>> {
        let n = self.uma.len();
        if scores.len() != n || ranks.len() != n {
            return None;
        }
        let mut seen = vec![false; n];
        for &rank in ranks {
            let index = (rank as usize).checked_sub(1).filter(|&i| i < n)?;
            if std::mem::replace(&mut seen[index], true) {
                return None;
            }
        }
        let oka = (self.back - self.start) * n as i64 / 100;
        Some(
            scores
                .iter()
                .zip(ranks)
                .map(|(&score, &rank)| {
                    (score as i64 - self.back) / 100
                        + self.uma[rank as usize - 1] * 10
                        + if rank == 1 { oka } else { 0 }
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_player_standings_balance_to_zero() {
        let tenths = YONMA
            .tenths(&[48_300, 31_200, 15_900, 4_600], &[1, 2, 3, 4])
            .unwrap();
        assert_eq!(
            tenths,
            vec![183 + 200 + 200, 12 + 100, -141 - 100, -254 - 200]
        );
        assert_eq!(tenths.iter().sum::<i64>(), 0);
    }

    #[test]
    fn three_player_first_takes_the_oka() {
        let tenths = SANMA.tenths(&[52_000, 38_000, 15_000], &[1, 2, 3]).unwrap();
        assert_eq!(tenths, vec![120 + 200 + 150, -20, -250 - 200]);
        assert_eq!(tenths.iter().sum::<i64>(), 0);
    }

    #[test]
    fn shared_or_missing_ranks_have_no_points() {
        assert!(YONMA.tenths(&[25_000; 4], &[1, 1, 3, 4]).is_none());
        assert!(YONMA.tenths(&[25_000; 3], &[1, 2, 3]).is_none());
    }
}
