use planar_optics::{
    pane_pixel_density, stereo_pixel_density, DensityState, Mat4, Pane, Quat, UVec2, Vec2, Vec3,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pane = Pane::new(Vec3::ZERO, Quat::IDENTITY, Vec2::new(1.0, 0.6))?;
    let eyes = [Vec3::new(-0.032, 0.1, 3.0), Vec3::new(0.032, 0.1, 3.0)];
    let views = pane.reflect_stereo(eyes)?;
    for (i, reflected) in views.into_iter().enumerate() {
        println!(
            "eye {i}: reflected position {:?}, bounds {:?}",
            reflected.reflected_eye(),
            reflected.frustum().bounds()
        );
        // Render scene geometry with reflected.clip_from_world().
        // When compositing on the pane, sample the reflection with U flipped.
    }

    // Estimate demand in each ORIGINAL eye, not in a mirror render target.
    let screen = UVec2::new(1440, 1600);
    let projection =
        glam::camera::rh::proj::directx::perspective_infinite_reverse(1.2, 1440.0 / 1600.0, 0.1);
    let demands = eyes.map(|eye| {
        pane_pixel_density(
            projection * Mat4::from_translation(-eye) * pane.world_from_pane(),
            pane.half_extents(),
            screen,
        )
    });
    let demand = stereo_pixel_density(demands);
    let mut state = DensityState::default();
    println!(
        "eye texel demand: {demand:?}, initial target: {:?}",
        state.sample(demand, UVec2::new(1024, 614), 0.0)
    );
    Ok(())
}
