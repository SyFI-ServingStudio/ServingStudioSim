//! Steps that launch no kernel: the same data under another shape or dtype. The name says which of these it is:
//! - [`reshape`], [`packed`]: the same elements; checked when recorded, or per batch if only the batch relates the row counts;
//! - [`quantized_by_producer`], [`quantized_by_consumer`]: a real dtype conversion inside a neighbouring launch;
//! - [`approximate_view`], [`approximate_dtype`]: the engine does something else here; the blueprint carries the reason.

use crate::timing::bridge::DType;
use crate::unison::dsl::{self, Approximation, CallKind, Extent, Tensor};

/// The same elements in the same order under another shape. Panics if the element counts provably differ; if only the batch
/// relates the row counts, every evaluated batch compares them. Not the same data: [`approximate_view`].
pub fn reshape(name: &str, input: Tensor, shape: Vec<Extent>) -> Tensor {
    let from = input.shape();
    match compare_element_counts(&from, &shape) {
        ElementCounts::Equal => {}
        ElementCounts::Different => panic!("{name}: cannot reshape {} into {}, the element counts differ; if this stands for something else, use approximate_view with a reason",
            dsl::shape_label(&from), dsl::shape_label(&shape)),
        ElementCounts::DependOnBatch => dsl::check_element_count_per_batch(name, [from, shape.clone()]),
    }
    relabel(name, input, shape, input.dtype())
}

/// Pieces that already lie next to each other along `axis`, as one tensor: the engine allocates or writes them that way, no copy.
pub fn packed(name: &str, pieces: &[Tensor], axis: usize) -> Tensor {
    let mut shape = pieces[0].shape();
    let mut total = shape[axis].fixed().clone();
    for piece in &pieces[1..] {
        let piece_shape = piece.shape();
        let same_beside_axis = piece_shape.len() == shape.len() && (0..shape.len()).all(|index| index == axis || piece_shape[index] == shape[index]);
        assert!(same_beside_axis && piece.dtype() == pieces[0].dtype(), "{name}: cannot pack {} {:?} with {} {:?} along dimension {axis}",
            dsl::shape_label(&shape), pieces[0].dtype(), dsl::shape_label(&piece_shape), piece.dtype());
        total = total + piece_shape[axis].fixed().clone();
    }
    shape[axis] = Extent::Fixed(total);
    let output = dsl::uninitialized_activation(&format!("{name}.output"), shape, pieces[0].dtype(), false);
    dsl::record_call(CallKind::Identity, name, pieces.to_vec(), vec![output], None);
    output
}

/// `input` in `dtype`: the launch that writes `input` also converts it. Returns `input` if it is already in `dtype`.
pub fn quantized_by_producer(name: &str, input: Tensor, dtype: DType) -> Tensor {
    converted_nearby(name, input, dtype, "the launch that writes this tensor also converts its dtype; there is no separate conversion launch")
}

/// [`quantized_by_producer`] for a conversion inside the launch that reads the result.
pub fn quantized_by_consumer(name: &str, input: Tensor, dtype: DType) -> Tensor {
    converted_nearby(name, input, dtype, "the launch that reads this tensor converts its dtype; there is no separate conversion launch")
}

fn converted_nearby(name: &str, input: Tensor, dtype: DType, note: &'static str) -> Tensor {
    if input.dtype() == dtype {
        return input;
    }
    let output = relabel(name, input, input.shape(), dtype);
    dsl::set_note(note);
    output
}

/// Stands for a tensor that is not `input`'s data under another shape. Nothing is checked; the call carries the approximation.
pub fn approximate_view(name: &str, input: Tensor, shape: Vec<Extent>, dtype: DType, approximation: Approximation) -> Tensor {
    relabel(name, input, shape, dtype).approximated(approximation)
}

/// [`approximate_view`] that changes only the dtype. Returns `input` if it is already in `dtype`.
pub fn approximate_dtype(name: &str, input: Tensor, dtype: DType, approximation: Approximation) -> Tensor {
    if input.dtype() == dtype {
        return input;
    }
    approximate_view(name, input, input.shape(), dtype, approximation)
}

fn relabel(name: &str, input: Tensor, shape: Vec<Extent>, dtype: DType) -> Tensor {
    let output = dsl::uninitialized_activation(&format!("{name}.output"), shape, dtype, false);
    dsl::record_call(CallKind::Identity, name, vec![input], vec![output], None);
    output
}

#[derive(Debug, PartialEq)]
enum ElementCounts {
    Equal,
    Different,
    DependOnBatch,
}

/// Cancels the row counts that appear on both sides, then compares the constants.
fn compare_element_counts(from: &[Extent], to: &[Extent]) -> ElementCounts {
    let split = |shape: &[Extent]| {
        let rows: Vec<_> = shape.iter().filter_map(|extent| match extent {
            Extent::BatchRows(source) | Extent::BatchRowsOn(source, _) => Some(*source),
            Extent::Fixed(_) => None,
        }).collect();
        let constant: u64 = shape.iter().filter_map(|extent| if let Extent::Fixed(dim) = extent { Some(u64::from(dim.get())) } else { None }).product();
        (rows, constant)
    };
    let ((from_rows, from_constant), (mut to_rows, to_constant)) = (split(from), split(to));
    let mut unmatched = false;
    for source in from_rows {
        match to_rows.iter().position(|other| *other == source) {
            Some(position) => drop(to_rows.swap_remove(position)),
            None => unmatched = true,
        }
    }
    if unmatched || !to_rows.is_empty() {
        ElementCounts::DependOnBatch
    } else if from_constant == to_constant {
        ElementCounts::Equal
    } else {
        ElementCounts::Different
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unison::batch::RowCountSource;
    use crate::unison::dsl::Recording;

    fn shape(rows: RowCountSource, widths: &[u32]) -> Vec<Extent> {
        std::iter::once(Extent::BatchRows(rows)).chain(widths.iter().map(|&width| Extent::Fixed(width.into()))).collect()
    }

    fn record(region: impl FnOnce(Tensor)) -> Recording {
        dsl::record("GPU", || {
            dsl::begin_program("forward".to_string());
            region(dsl::input_port("input", shape(RowCountSource::Tokens, &[4, 6]), DType::Bf16, false));
            dsl::end_program();
        })
    }

    #[test]
    fn equal_element_counts_reshape() {
        record(|input| assert_eq!(reshape("flat", input, shape(RowCountSource::Tokens, &[24])).shape(), shape(RowCountSource::Tokens, &[24])));
    }

    #[test]
    #[should_panic(expected = "flat: cannot reshape [Tokens, 4, 6] into [Tokens, 25]")]
    fn different_element_counts_do_not_reshape() {
        record(|input| { reshape("flat", input, shape(RowCountSource::Tokens, &[25])); });
    }

    #[test]
    fn row_counts_that_only_the_batch_relates_are_left_to_the_batch() {
        let recording = record(|input| { reshape("flat", input, shape(RowCountSource::Requests, &[24])); });
        assert_eq!(recording.element_count_checks.len(), 1);
        assert!(record(|input| { reshape("flat", input, shape(RowCountSource::Tokens, &[24])); }).element_count_checks.is_empty());
    }

    #[test]
    #[should_panic(expected = "cannot pack")]
    fn packed_pieces_agree_beside_the_axis() {
        record(|input| {
            let narrow = dsl::input_port("narrow", shape(RowCountSource::Tokens, &[3, 6]), DType::Bf16, false);
            packed("pair", &[input, narrow], 2);
        });
    }

    #[test]
    fn packed_pieces_add_up_along_the_axis() {
        record(|input| {
            let narrow = dsl::input_port("narrow", shape(RowCountSource::Tokens, &[3, 6]), DType::Bf16, false);
            assert_eq!(packed("pair", &[input, narrow], 1).shape(), shape(RowCountSource::Tokens, &[7, 6]));
        });
    }

    #[test]
    #[should_panic(expected = "an approximation needs a reason")]
    fn approximations_need_a_reason() {
        record(|input| { approximate_dtype("priced", input, DType::Fp32, Approximation::PriceOnly(" ")); });
    }
}
