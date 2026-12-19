//! Zero-copy, GIL-free Rust kernels for HokusaiPress bilevel processing.
//!
//! Exposed C ABI functions:
//! - `hp_despeckle_bilevel_8conn`: RLE 2-pass union-find 8-connected despeckle.
//! - `hp_pack_bilevel_bits`: MSB-first bit-packing matching `np.packbits(binary > 0, axis=1)`.
//! - `hp_binarize_and_despeckle`: Fused threshold + in-place 8-connected despeckle.

use rayon::prelude::*;

/// Pixel count threshold above which parallel rayon execution is enabled.
const PAR_THRESHOLD: usize = 262_144;

/// A maximal contiguous horizontal run of ink pixels (`value == 0`) in one row.
/// Stored as half-open column range `[x0, x1)`.
#[derive(Clone, Copy)]
struct Run {
    x0: u32,
    x1: u32,
}

/// Union-find node tracking bounding box and pixel area for a component root.
#[derive(Clone, Copy)]
struct Comp {
    parent: u32,
    rank: u8,
    area: u32,
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
}

#[inline(always)]
fn find_root(comps: &mut [Comp], mut x: u32) -> u32 {
    loop {
        let p = comps[x as usize].parent;
        if p == x {
            return x;
        }
        let gp = comps[p as usize].parent;
        comps[x as usize].parent = gp;
        x = gp;
    }
}

#[inline(always)]
fn union_nodes(comps: &mut [Comp], a: u32, b: u32) {
    let mut ra = find_root(comps, a);
    let mut rb = find_root(comps, b);
    if ra == rb {
        return;
    }
    let rank_a = comps[ra as usize].rank;
    let rank_b = comps[rb as usize].rank;
    if rank_a < rank_b {
        std::mem::swap(&mut ra, &mut rb);
    } else if rank_a == rank_b {
        comps[ra as usize].rank = rank_a.saturating_add(1);
    }
    let cb = comps[rb as usize];
    let ca = &mut comps[ra as usize];
    ca.area = ca.area.saturating_add(cb.area);
    ca.min_x = ca.min_x.min(cb.min_x);
    ca.max_x = ca.max_x.max(cb.max_x);
    ca.min_y = ca.min_y.min(cb.min_y);
    ca.max_y = ca.max_y.max(cb.max_y);
    comps[rb as usize].parent = ra;
}

/// Scan a single row into maximal contiguous runs of `0x00` bytes (ink).
/// Uses 8-byte SWAR scans so white-paper regions skip quickly at memory speed.
#[inline]
fn scan_row_runs(row: &[u8], out: &mut Vec<Run>) {
    let w = row.len();
    let mut x = 0usize;

    while x < w {
        // Skip non-zero (paper) bytes 8 at a time.
        while x + 8 <= w {
            let chunk = u64::from_le_bytes(row[x..x + 8].try_into().unwrap());
            // Classic SWAR zero-byte test: bit 8*k+7 is guaranteed set at the first zero byte
            // (later bytes may have false positives from borrows, so trailing_zeros() >> 3 is exact).
            let mask = chunk.wrapping_sub(0x0101_0101_0101_0101) & !chunk & 0x8080_8080_8080_8080;
            if mask != 0 {
                x += (mask.trailing_zeros() >> 3) as usize;
                break;
            }
            x += 8;
        }
        while x < w && row[x] != 0 {
            x += 1;
        }
        if x >= w {
            break;
        }

        let x0 = x;
        x += 1;

        // Skip zero (ink) bytes 8 at a time.
        while x + 8 <= w {
            let chunk = u64::from_le_bytes(row[x..x + 8].try_into().unwrap());
            if chunk != 0 {
                x += (chunk.trailing_zeros() >> 3) as usize;
                break;
            }
            x += 8;
        }
        while x < w && row[x] == 0 {
            x += 1;
        }

        out.push(Run {
            x0: x0 as u32,
            x1: x as u32,
        });
    }
}

/// Core 8-connected component despeckle using RLE 2-pass union-find.
///
/// Ink pixels are `0`, paper pixels are non-zero (whitened to `255` when dropped).
/// A component is removed iff:
/// `area <= max_area && (max_x - min_x + 1) <= max_dim && (max_y - min_y + 1) <= max_dim`.
fn despeckle_bilevel_8conn(
    data: &mut [u8],
    h: usize,
    w: usize,
    max_area: u32,
    max_dim: u32,
) -> i32 {
    if h == 0 || w == 0 || max_area == 0 || max_dim == 0 {
        return 0;
    }
    if h > u32::MAX as usize || w > u32::MAX as usize {
        return -1;
    }
    let total = match h.checked_mul(w) {
        Some(t) => t,
        None => return -1,
    };
    if data.len() < total {
        return -1;
    }

    // Pass 1a: Extract horizontal ink runs per row.
    // For large pages, extract strips in parallel via rayon to saturate memory bandwidth.
    let (runs, row_offsets): (Vec<Run>, Vec<usize>) = if total >= PAR_THRESHOLD {
        let strip_rows = 128usize;
        let strips: Vec<(Vec<Run>, Vec<usize>)> = data
            .par_chunks(strip_rows * w)
            .map(|strip| {
                let n_rows = strip.len() / w;
                let mut local_runs = Vec::with_capacity(n_rows.min(1024) * 4);
                let mut local_counts = Vec::with_capacity(n_rows);
                for row in strip.chunks_exact(w) {
                    let start = local_runs.len();
                    scan_row_runs(row, &mut local_runs);
                    local_counts.push(local_runs.len() - start);
                }
                (local_runs, local_counts)
            })
            .collect();

        let total_runs: usize = strips.iter().map(|(r, _)| r.len()).sum();
        if total_runs > u32::MAX as usize {
            return -1;
        }
        let mut all_runs = Vec::with_capacity(total_runs);
        let mut offsets = Vec::with_capacity(h + 1);
        offsets.push(0);
        for (mut sr, counts) in strips {
            all_runs.append(&mut sr);
            for c in counts {
                let prev = *offsets.last().unwrap();
                offsets.push(prev + c);
            }
        }
        (all_runs, offsets)
    } else {
        let mut all_runs = Vec::with_capacity(h.min(4096) * 4);
        let mut offsets = Vec::with_capacity(h + 1);
        offsets.push(0);
        for row in data.chunks_exact(w) {
            scan_row_runs(row, &mut all_runs);
            offsets.push(all_runs.len());
        }
        if all_runs.len() > u32::MAX as usize {
            return -1;
        }
        (all_runs, offsets)
    };

    if runs.is_empty() {
        return 0;
    }

    // Pass 1b: Build union-find over runs using 8-connected overlap with the previous row.
    let n_runs = runs.len();
    let mut comps = Vec::with_capacity(n_runs);

    let mut prev_start = 0usize;
    let mut prev_end = 0usize;

    for y in 0..h {
        let y_u32 = y as u32;
        let curr_start = row_offsets[y];
        let curr_end = row_offsets[y + 1];

        let mut prev_idx = prev_start;
        for id in curr_start..curr_end {
            let r = runs[id];
            comps.push(Comp {
                parent: id as u32,
                rank: 0,
                area: r.x1 - r.x0,
                min_x: r.x0,
                max_x: r.x1 - 1,
                min_y: y_u32,
                max_y: y_u32,
            });

            if prev_idx < prev_end {
                // Skip previous runs strictly to the left (cannot 8-connect to [r.x0, r.x1)).
                while prev_idx < prev_end && runs[prev_idx].x1 < r.x0 {
                    prev_idx += 1;
                }
                // Two half-open runs [px0, px1) and [x0, x1) are 8-connected iff
                // px0 <= x1 && px1 >= x0.
                let mut k = prev_idx;
                while k < prev_end && runs[k].x0 <= r.x1 {
                    union_nodes(&mut comps, id as u32, k as u32);
                    k += 1;
                }
                // Keep the last touched run active: a subsequent run in this row
                // may also overlap its right tail.
                if k > prev_idx {
                    prev_idx = k - 1;
                }
            }
        }

        prev_start = curr_start;
        prev_end = curr_end;
    }

    // Pass 2: Whiten runs belonging to components within (max_area, max_dim).
    for y in 0..h {
        let curr_start = row_offsets[y];
        let curr_end = row_offsets[y + 1];
        if curr_start == curr_end {
            continue;
        }
        let row_off = y * w;
        for id in curr_start..curr_end {
            let root = find_root(&mut comps, id as u32);
            let c = &comps[root as usize];
            if c.area <= max_area
                && (c.max_x - c.min_x + 1) <= max_dim
                && (c.max_y - c.min_y + 1) <= max_dim
            {
                let r = runs[id];
                let start = row_off + r.x0 as usize;
                let end = row_off + r.x1 as usize;
                data[start..end].fill(255);
            }
        }
    }

    0
}

/// Remove small 8-connected ink components (`binary == 0`) in-place by whitening to `255`.
///
/// # Safety
/// `binary` must be non-null and point to at least `h * w` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn hp_despeckle_bilevel_8conn(
    binary: *mut u8,
    h: usize,
    w: usize,
    max_area: u32,
    max_dim: u32,
) -> i32 {
    if binary.is_null() {
        return -1;
    }
    if h == 0 || w == 0 {
        return 0;
    }
    let total = match h.checked_mul(w) {
        Some(t) => t,
        None => return -1,
    };
    let data = std::slice::from_raw_parts_mut(binary, total);
    despeckle_bilevel_8conn(data, h, w, max_area, max_dim)
}

/// Branchless MSB-first pack of 8 bytes (nonzero -> 1, zero -> 0) into 1 byte.
#[inline(always)]
fn pack8_swar(bytes: [u8; 8]) -> u8 {
    let v = u64::from_le_bytes(bytes);
    // Map each nonzero byte to 0x80 and zero byte to 0x00 with zero cross-byte carry.
    let nz = (v | (v & 0x7f7f_7f7f_7f7f_7f7f).wrapping_add(0x7f7f_7f7f_7f7f_7f7f))
        & 0x8080_8080_8080_8080;
    // Gather bit 7->7, 15->6, 23->5, 31->4, 39->3, 47->2, 55->1, 63->0.
    // Lower bytes never carry into bit 56.
    ((nz >> 7).wrapping_mul(0x8040_2010_0804_0201) >> 56) as u8
}

#[inline]
fn pack_row(src: &[u8], dst: &mut [u8]) {
    let full = src.len() / 8;
    let chunks = src.chunks_exact(8);
    let rem = chunks.remainder();
    for (chunk, out_byte) in chunks.zip(dst[..full].iter_mut()) {
        *out_byte = pack8_swar(chunk.try_into().unwrap());
    }
    if !rem.is_empty() {
        let mut last = 0u8;
        for (k, &v) in rem.iter().enumerate() {
            last |= ((v != 0) as u8) << (7 - k);
        }
        dst[full] = last;
    }
}

/// Pack an `h x w` uint8 image into MSB-first packed bits (`v > 0` -> 1, `v == 0` -> 0),
/// each row zero-padded to `row_bytes = (w + 7) / 8`, matching `np.packbits(binary > 0, axis=1)`.
///
/// # Safety
/// `binary` must point to at least `h * w` readable bytes.
/// `out` must point to at least `h * ((w + 7) / 8)` writable bytes, non-overlapping with `binary`.
#[no_mangle]
pub unsafe extern "C" fn hp_pack_bilevel_bits(
    binary: *const u8,
    h: usize,
    w: usize,
    out: *mut u8,
) -> i32 {
    if binary.is_null() || out.is_null() {
        return -1;
    }
    if h == 0 || w == 0 {
        return 0;
    }
    let row_bytes = (w + 7) / 8;
    let in_len = match h.checked_mul(w) {
        Some(t) => t,
        None => return -1,
    };
    let out_len = match h.checked_mul(row_bytes) {
        Some(t) => t,
        None => return -1,
    };

    let src = std::slice::from_raw_parts(binary, in_len);
    let dst = std::slice::from_raw_parts_mut(out, out_len);

    if in_len >= PAR_THRESHOLD {
        src.par_chunks_exact(w)
            .zip(dst.par_chunks_exact_mut(row_bytes))
            .for_each(|(s_row, d_row)| pack_row(s_row, d_row));
    } else {
        for (s_row, d_row) in src.chunks_exact(w).zip(dst.chunks_exact_mut(row_bytes)) {
            pack_row(s_row, d_row);
        }
    }

    0
}

/// Fused threshold (`gray[i] > thr ? 255 : 0`) followed by in-place 8-connected despeckle.
///
/// # Safety
/// `gray` must point to `h * w` readable bytes and `out` to `h * w` writable bytes.
/// They must either be identical (in-place) or non-overlapping.
#[no_mangle]
pub unsafe extern "C" fn hp_binarize_and_despeckle(
    gray: *const u8,
    out: *mut u8,
    h: usize,
    w: usize,
    thr: u8,
    max_area: u32,
    max_dim: u32,
) -> i32 {
    if gray.is_null() || out.is_null() {
        return -1;
    }
    if h == 0 || w == 0 {
        return 0;
    }
    let total = match h.checked_mul(w) {
        Some(t) => t,
        None => return -1,
    };

    if gray == out as *const u8 {
        let dst = std::slice::from_raw_parts_mut(out, total);
        if total >= PAR_THRESHOLD {
            dst.par_chunks_mut(w).for_each(|row| {
                for p in row.iter_mut() {
                    *p = if *p > thr { 255 } else { 0 };
                }
            });
        } else {
            for p in dst.iter_mut() {
                *p = if *p > thr { 255 } else { 0 };
            }
        }
        despeckle_bilevel_8conn(dst, h, w, max_area, max_dim)
    } else {
        let src = std::slice::from_raw_parts(gray, total);
        let dst = std::slice::from_raw_parts_mut(out, total);
        if total >= PAR_THRESHOLD {
            src.par_chunks_exact(w)
                .zip(dst.par_chunks_exact_mut(w))
                .for_each(|(s_row, d_row)| {
                    for (&s, d) in s_row.iter().zip(d_row.iter_mut()) {
                        *d = if s > thr { 255 } else { 0 };
                    }
                });
        } else {
            for (&s, d) in src.iter().zip(dst.iter_mut()) {
                *d = if s > thr { 255 } else { 0 };
            }
        }
        despeckle_bilevel_8conn(dst, h, w, max_area, max_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack8_swar_exhaustive() {
        for mask in 0u16..256 {
            let mut bytes = [0u8; 8];
            let mut expected = 0u8;
            for k in 0..8 {
                if (mask & (1 << k)) != 0 {
                    // Test varied nonzero values including 1, 127, 128, 255.
                    bytes[k] = match k % 4 {
                        0 => 1,
                        1 => 127,
                        2 => 128,
                        _ => 255,
                    };
                    expected |= 1 << (7 - k);
                }
            }
            assert_eq!(pack8_swar(bytes), expected, "mask={mask:#010b}");
        }
    }

    #[test]
    fn test_despeckle_diagonal_chain() {
        let mut img = vec![255u8; 5 * 5];
        for i in 0..5 {
            img[i * 5 + i] = 0;
        }
        // Single 8-connected diagonal chain of area 5, dim 5x5.
        let mut copy = img.clone();
        assert_eq!(despeckle_bilevel_8conn(&mut copy, 5, 5, 4, 10), 0);
        assert_eq!(copy, img);
        assert_eq!(despeckle_bilevel_8conn(&mut copy, 5, 5, 5, 4), 0);
        assert_eq!(copy, img);
        assert_eq!(despeckle_bilevel_8conn(&mut copy, 5, 5, 5, 5), 0);
        assert!(copy.iter().all(|&p| p == 255));
    }
}
