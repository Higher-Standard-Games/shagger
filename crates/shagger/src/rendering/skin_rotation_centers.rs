//! Optimized centres of rotation for skinning (Le and Hodgins, "Real-time
//! Skeletal Skinning with Optimized Centers of Rotation", SIGGRAPH 2016),
//! for [`ModelRenderer::set_rotation_centers`](super::model_renderer::ModelRenderer::set_rotation_centers).
//!
//! Linear blend skinning averages the joints' matrices, which collapses a
//! bending elbow and pinches a twisting wrist ("candy wrapper"). Centre of
//! rotation skinning turns each vertex by the blend of its joints'
//! rotations (as dual quaternions do) about a centre that moves with linear
//! blending. A vertex's centre is the area-weighted mean of the reference
//! mesh's triangles whose weights are like its own, so neighbouring
//! vertices share a pivot inside the limb and the surface keeps its volume
//! without the bulge dual quaternions add.
//!
//! Vertices with one influence, or with no similar triangle, get their own
//! position as centre, which is exactly linear blending.

/// One vertex's influences: up to eight (joint, weight) pairs.
pub type Influences = [(u32, f32); 8];

/// The reference surface the centres are found on, usually the body.
pub struct RotationReference<'a> {
    pub positions: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
    pub influences: &'a [Influences],
}

/// How alike two weight vectors are in their shared pairs of joints
/// (the paper's similarity, with its sigma of 0.1).
fn similarity(a: &[(u32, f32)], b: &[(u32, f32)]) -> f32 {
    const SIGMA_SQUARED: f32 = 0.01;
    let mut total = 0.0;
    for (x, &(j, aj)) in a.iter().enumerate() {
        let Some(&(_, bj)) = b.iter().find(|(k, _)| *k == j) else {
            continue;
        };
        for &(k, ak) in &a[x + 1..] {
            let Some(&(_, bk)) = b.iter().find(|(m, _)| *m == k) else {
                continue;
            };
            let d = aj * bk - ak * bj;
            total += aj * ak * bj * bk * (-(d * d) / SIGMA_SQUARED).exp();
        }
    }
    total
}

/// The significant influences, merged by joint.
fn compact(influences: &Influences) -> Vec<(u32, f32)> {
    let mut out: Vec<(u32, f32)> = Vec::with_capacity(8);
    for &(joint, weight) in influences {
        if weight <= 1e-4 {
            continue;
        }
        match out.iter_mut().find(|(j, _)| *j == joint) {
            Some(entry) => entry.1 += weight,
            None => out.push((joint, weight)),
        }
    }
    out
}

/// Joint pairs a weight vector spans, as `(low << 32) | high` keys.
fn pairs(weights: &[(u32, f32)]) -> impl Iterator<Item = u64> + '_ {
    weights.iter().enumerate().flat_map(move |(x, &(j, wj))| {
        weights[x + 1..]
            .iter()
            .filter(move |&&(_, wk)| wj * wk > 1e-4)
            .map(move |&(k, _)| {
                let (lo, hi) = if j < k { (j, k) } else { (k, j) };
                (u64::from(lo) << 32) | u64::from(hi)
            })
    })
}

/// The centre of rotation of each target vertex (its position and
/// influences), found on `reference`. Positions are in the same bind
/// space as the reference's.
#[must_use]
pub fn rotation_centers(
    reference: &RotationReference<'_>,
    positions: &[[f32; 3]],
    influences: &[Influences],
) -> Vec<[f32; 3]> {
    use std::collections::HashMap;
    // The reference's triangles: weights, area and centroid.
    let mut triangle_weights = Vec::with_capacity(reference.triangles.len());
    let mut triangle_area_centroid = Vec::with_capacity(reference.triangles.len());
    let mut by_pair: HashMap<u64, Vec<u32>> = HashMap::new();
    for (t, tri) in reference.triangles.iter().enumerate() {
        let corner = |i: u32| glam::Vec3::from(reference.positions[i as usize]);
        let (a, b, c) = (corner(tri[0]), corner(tri[1]), corner(tri[2]));
        let area = (b - a).cross(c - a).length() * 0.5;
        let mut merged: Influences = [(0, 0.0); 8];
        let mut count = 0;
        for &v in tri {
            for &(joint, weight) in &compact(&reference.influences[v as usize]) {
                let weight = weight / 3.0;
                if let Some(entry) = merged[..count].iter_mut().find(|(j, _)| *j == joint) {
                    entry.1 += weight;
                } else if count < 8 {
                    merged[count] = (joint, weight);
                    count += 1;
                }
            }
        }
        let weights = compact(&merged);
        for key in pairs(&weights) {
            by_pair.entry(key).or_default().push(t as u32);
        }
        triangle_weights.push(weights);
        triangle_area_centroid.push((area, (a + b + c) / 3.0));
    }
    let solve = |range: std::ops::Range<usize>| -> Vec<[f32; 3]> {
        let mut seen = vec![u32::MAX; reference.triangles.len()];
        range
            .map(|i| {
                let weights = compact(&influences[i]);
                if weights.len() < 2 {
                    return positions[i];
                }
                let mut sum = glam::Vec3::ZERO;
                let mut total = 0.0;
                for key in pairs(&weights) {
                    for &t in by_pair.get(&key).map_or(&[][..], Vec::as_slice) {
                        if seen[t as usize] == i as u32 {
                            continue;
                        }
                        seen[t as usize] = i as u32;
                        let s = similarity(&weights, &triangle_weights[t as usize]);
                        let (area, centroid) = triangle_area_centroid[t as usize];
                        sum += centroid * (s * area);
                        total += s * area;
                    }
                }
                if total > 1e-12 {
                    (sum / total).into()
                } else {
                    positions[i]
                }
            })
            .collect()
    };
    let n = positions.len().min(influences.len());
    let threads = std::thread::available_parallelism().map_or(1, usize::from).clamp(1, 8);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|start| {
                let solve = &solve;
                scope.spawn(move || solve(start..(start + chunk).min(n)))
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("rotation centre worker"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tube along +X from 0 to 2, bending at x = 1: joint 0 owns the
    /// left half, joint 1 the right, blended across the middle.
    fn tube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<Influences>) {
        let rings = 21;
        let sides = 12;
        let mut positions = Vec::new();
        let mut influences = Vec::new();
        for r in 0..rings {
            let x = 2.0 * r as f32 / (rings - 1) as f32;
            let w1 = ((x - 0.7) / 0.6).clamp(0.0, 1.0);
            for s in 0..sides {
                let angle = std::f32::consts::TAU * s as f32 / sides as f32;
                positions.push([x, 0.1 * angle.cos(), 0.1 * angle.sin()]);
                let mut inf = [(0, 0.0); 8];
                inf[0] = (0, 1.0 - w1);
                inf[1] = (1, w1);
                influences.push(inf);
            }
        }
        let mut triangles = Vec::new();
        for r in 0..rings - 1 {
            for s in 0..sides {
                let a = (r * sides + s) as u32;
                let b = (r * sides + (s + 1) % sides) as u32;
                let c = a + sides as u32;
                let d = b + sides as u32;
                triangles.push([a, c, b]);
                triangles.push([b, c, d]);
            }
        }
        (positions, triangles, influences)
    }

    #[test]
    fn blended_vertices_turn_about_the_limb_axis() {
        let (positions, triangles, influences) = tube();
        let reference = RotationReference {
            positions: &positions,
            triangles: &triangles,
            influences: &influences,
        };
        let centers = rotation_centers(&reference, &positions, &influences);
        for (i, (p, c)) in positions.iter().zip(&centers).enumerate() {
            let blended = influences[i][0].1 > 1e-3 && influences[i][1].1 > 1e-3;
            if blended {
                // Inside the tube, on its axis, near the vertex's ring.
                assert!(c[1].abs() < 0.02 && c[2].abs() < 0.02, "{i}: {c:?}");
                assert!((c[0] - p[0]).abs() < 0.3, "{i}: {c:?} vs {p:?}");
            } else {
                assert_eq!(c, p, "single influence keeps linear blending");
            }
        }
    }

    #[test]
    fn similarity_prefers_matching_weights() {
        let a = [(0, 0.5), (1, 0.5)];
        let same = similarity(&a, &[(0, 0.5), (1, 0.5)]);
        let near = similarity(&a, &[(0, 0.6), (1, 0.4)]);
        let far = similarity(&a, &[(0, 0.95), (1, 0.05)]);
        let other = similarity(&a, &[(2, 0.5), (3, 0.5)]);
        assert!(same > near && near > far && far >= 0.0);
        assert_eq!(other, 0.0);
    }
}
