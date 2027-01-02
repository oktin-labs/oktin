use oktin_backend::PagedBatch;

fn packed() -> PagedBatch {
    PagedBatch {
        block_size: 2,
        tokens: vec![1, 0, 4],
        positions: vec![3, 0, 1],
        seq_indices: vec![0, 1, 1],
        block_tables: vec![vec![2, 0], vec![1]],
        logits_rows: vec![0, 2],
    }
}

#[test]
fn packed_rows_translate_independent_positions() {
    let b = packed();
    b.validate(6, 5).unwrap();
    assert_eq!((b.slot(0), b.slot(1), b.slot(2)), (1, 2, 3));
}

#[test]
fn reject_aliasing_incomplete_or_out_of_range_device_inputs() {
    let mutations: &[fn(&mut PagedBatch)] = &[
        |b| b.block_tables[1][0] = 2,
        |b| b.block_tables[0][0] = usize::MAX,
        |b| b.positions[0] = 4,
        |b| b.positions[2] = 0,
        |b| b.block_size = 0,
        |b| b.tokens[0] = 5,
        |b| b.seq_indices[0] = 2,
        |b| b.logits_rows.push(3),
        |b| b.logits_rows[1] = 0,
        |b| b.positions.clear(),
        |b| {
            b.seq_indices.pop();
        },
        |b| b.block_tables[1][0] = 3,
        |b| b.seq_indices = vec![0, 1, 0],
        |b| b.positions[0] = usize::MAX,
        |b| b.tokens.clear(),
        |b| {
            b.tokens.pop();
        },
    ];
    for change in mutations {
        let mut b = packed();
        change(&mut b);
        assert!(b.validate(6, 5).is_err(), "{b:?}");
    }
}

#[test]
fn single_decode_row_is_valid_but_empty_batch_is_not() {
    let mut batch = PagedBatch {
        block_size: 1,
        tokens: vec![0],
        positions: vec![0],
        seq_indices: vec![0],
        block_tables: vec![vec![0]],
        logits_rows: vec![0],
    };
    batch.validate(1, 1).unwrap();
    batch.tokens.clear();
    batch.positions.clear();
    batch.seq_indices.clear();
    batch.logits_rows.clear();
    assert!(batch.validate(1, 1).is_err());
}

#[test]
fn shared_page_is_read_only_and_at_the_same_logical_position() {
    let mut batch = PagedBatch {
        block_size: 2,
        tokens: vec![1, 2],
        positions: vec![2, 2],
        seq_indices: vec![0, 1],
        block_tables: vec![vec![0, 1], vec![0, 2]],
        logits_rows: vec![0, 1],
    };
    batch.validate(8, 4).unwrap();
    batch.positions[1] = 1;
    assert!(batch.validate(8, 4).is_err());
    batch.positions[1] = 4;
    batch.block_tables[1] = vec![2, 0, 3];
    assert!(batch.validate(8, 4).is_err());
    batch.block_tables[1] = vec![0, 0, 3];
    assert!(batch.validate(8, 4).is_err());
}
