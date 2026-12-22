# planar-optics

Engine-independent rectangular planar reflection geometry for desktop, VR and other stereo displays. Given a physical plane and an eye pose, compute the reflected camera, asymmetric frustum and clip matrix. Estimate pixel demand conservatively, including oblique views, and select bounded render target sizes without rapid oscillation.

```toml
[dependencies]
planar-optics = "0.1"
```

```rust
use planar_optics::{Pane, Quat, Vec2, Vec3};

fn main() -> Result<(), planar_optics::OpticsError> {
    let pane = Pane::new(Vec3::ZERO, Quat::IDENTITY, Vec2::new(1.0, 0.6))?;
    let [left, right] = pane.reflect_stereo([
        Vec3::new(-0.032, 0.1, 2.0),
        Vec3::new( 0.032, 0.1, 2.0),
    ])?;
    let left_view_projection = left.clip_from_world();
    let right_view_projection = right.clip_from_world();
    println!("{left_view_projection:?} {right_view_projection:?}");
    Ok(())
}
```

## Coordinate conventions

- World position and orientation are explicit. Pane local +Z faces the observer; +X is right and +Y is up.
- Dimensions are **physical half-extents**. Apply scale before constructing the pane; sheared and curved surfaces are outside the API.
- Camera coordinates are right-handed with viewing direction -Z. The projection uses infinite far distance, reverse-Z, and the [0, 1] clip-depth range. Near-plane depth is 1.
- Reflected camera right is pane -X. When displaying the reflection texture on the pane, flip U. Use the reflected eye pose for each eye independently.
- Frustum crops use top-left pixel coordinates. The pane itself serves as the near-clip plane; no separate oblique clip-plane approximation is needed for this camera construction.

Use `pane_pixel_density` with each original eye's pane-to-clip matrix and viewport, and combine via `stereo_pixel_density` before sampling `DensityState`. Missing or uncertain eye results use full resolution. The policy waits 200 ms before lowering resolution and restores it immediately when demand rises.

```sh
cargo run --example stereo
cargo test --all-targets
cargo test --doc
```

## Scope and verification

The math is extracted from Fren's original planar mirror optics and generalized for independent consumers; a single `glam` dependency provides vector/matrix types (re-exported for convenience). This crate contains no game code, assets, scene loader, engine adapter, GPU shader, camera lifecycle, visibility or OpenXR runtime integration.

Tests exercise reflection geometry, asymmetric stereo projections, near-plane depth, viewport crops, conservative demand estimation, numerical failure cases and texture hysteresis. They do not establish rendered image quality, headset performance or compatibility with a specific graphics backend; integrators must validate those separately.

## License

Original crate code: MIT OR Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).
