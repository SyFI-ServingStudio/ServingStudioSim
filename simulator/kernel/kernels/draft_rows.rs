//! Shared by the DFlash2 draft-chain kinds: the row axis they are measured on.

/// Row counts of one launch: a DP rank's draft block rows
/// (`requests * (1 + draft_tokens)`) and context rows, dense where the
/// per-rank batches sit.
pub(crate) const DRAFT_ROW_AXIS: [u32; 18] = [
    8, 16, 32, 64, 128, 192, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 3072, 4096, 8192,
];

pub(crate) fn draft_row_axis() -> Vec<f64> {
    DRAFT_ROW_AXIS.iter().map(|&x| f64::from(x)).collect()
}

/// [`DRAFT_ROW_AXIS`] for a launch whose rows are whole draft blocks of
/// `block_len` (`1 + draft_tokens`): each point rounded up to a multiple of
/// `block_len`, duplicates dropped. A power-of-two `block_len` up to 8 keeps
/// the axis unchanged.
pub(crate) fn draft_block_row_axis(block_len: u32) -> Vec<f64> {
    let block = block_len.max(1);
    let mut rows: Vec<u32> = DRAFT_ROW_AXIS
        .iter()
        .map(|&x| x.div_ceil(block) * block)
        .collect();
    rows.dedup();
    rows.into_iter().map(f64::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_rows_are_whole_blocks_and_power_of_two_blocks_keep_the_axis() {
        for block in [1, 2, 4, 8] {
            assert_eq!(draft_block_row_axis(block), draft_row_axis());
        }
        let six = draft_block_row_axis(6);
        assert!(six.iter().all(|&rows| rows as u32 % 6 == 0), "{six:?}");
        assert!(six.windows(2).all(|pair| pair[0] < pair[1]), "{six:?}");
        assert_eq!(six.first(), Some(&12.0));
        assert_eq!(six.last(), Some(&8196.0));
    }
}
