use planar_optics::*;

fn setup() -> (Pane, Vec3) {
    (
        Pane::new(
            Vec3::new(1., 1.5, -3.),
            Quat::from_rotation_y(0.4) * Quat::from_rotation_x(0.1),
            Vec2::new(1., 1.2),
        )
        .unwrap(),
        Vec3::new(1.6, 1.7, 0.5),
    )
}

fn near(a: f32, b: f32, eps: f32) {
    assert!((a - b).abs() <= eps, "{a} != {b}, eps={eps}");
}

#[test]
fn pane_corners_are_exact_frustum_edges() {
    let (pane, eye) = setup();
    let cam = pane.reflect_eye(eye).unwrap();
    near(
        pane.normal().dot(eye - pane.origin())
            + pane.normal().dot(cam.reflected_eye() - pane.origin()),
        0.0,
        1e-4,
    );
    let m = cam.clip_from_world();
    let h = pane.half_extents();
    for (sx, sy) in [(1., 1.), (-1., 1.), (1., -1.), (-1., -1.)] {
        let p = m.project_point3(pane.local_to_world(Vec3::new(sx * h.x, sy * h.y, 0.)));
        near(p.x, -sx, 1e-4);
        near(p.y, sy, 1e-4);
        near(p.z, 1., 1e-4);
    }
    let ahead = m.project_point3(pane.local_to_world(Vec3::new(0.2, -0.3, 2.)));
    assert!(ahead.z > 0. && ahead.z < 1. && ahead.x.abs() < 1. && ahead.y.abs() < 1.);
    let behind = m.project_point3(pane.local_to_world(Vec3::new(0., 0., -0.5)));
    assert!(behind.z > 1.);
}

#[test]
fn frustum_corners_match_projection_at_multiple_depths() {
    let (pane, eye) = setup();
    let p = pane.reflect_eye(eye).unwrap().frustum();
    for dist in [p.near(), 10., 1_000.] {
        let points = p.corners_at(dist).unwrap();
        for (point, expected) in
            points
                .into_iter()
                .zip([(1., -1.), (1., 1.), (-1., 1.), (-1., -1.)])
        {
            let projected = p.clip_from_view().project_point3(point);
            near(projected.x, expected.0, 1e-5);
            near(projected.y, expected.1, 1e-5);
            near(projected.z, p.near() / dist, 1e-5);
        }
    }
}

#[test]
fn stereo_has_independent_off_axis_views() {
    let pane = Pane::new(Vec3::ZERO, Quat::IDENTITY, Vec2::new(1., 1.2)).unwrap();
    let eyes = [Vec3::new(-0.032, 0.2, 2.), Vec3::new(0.032, 0.2, 2.)];
    let [left, right] = pane.reflect_stereo(eyes).unwrap();
    near(
        left.reflected_eye().distance(right.reflected_eye()),
        0.064,
        1e-6,
    );
    assert_ne!(left.frustum().bounds(), right.frustum().bounds());
    let point = Vec3::new(0., 0., 1.);
    assert!(left.clip_from_world().project_point3(point).x.abs() > 0.005);
    assert!(
        left.clip_from_world().project_point3(point).x
            * right.clip_from_world().project_point3(point).x
            < 0.
    );
    for view in [left, right] {
        near(
            view.clip_from_world().project_point3(Vec3::ZERO).x,
            0.,
            1e-6,
        );
    }
}

#[test]
fn crop_uses_top_left_pixel_origin() {
    let p = Frustum::new(1., -2., 2., -1., 1.).unwrap();
    assert_eq!(
        p.crop(UVec2::new(400, 200), UVec2::ZERO, UVec2::new(200, 100))
            .unwrap()
            .bounds(),
        [-2., 0., 0., 1.]
    );
    assert_eq!(
        p.crop(
            UVec2::new(400, 200),
            UVec2::new(200, 100),
            UVec2::new(200, 100)
        )
        .unwrap()
        .bounds(),
        [0., 2., -1., 0.]
    );
    assert_eq!(
        p.crop(UVec2::new(400, 200), UVec2::ZERO, UVec2::new(400, 200))
            .unwrap(),
        p
    );
    assert_eq!(
        p.crop(UVec2::splat(2), UVec2::splat(u32::MAX), UVec2::ONE),
        Err(OpticsError::SubviewOutOfBounds)
    );
}

#[test]
fn invalid_inputs_are_explicit() {
    assert_eq!(
        Pane::new(Vec3::NAN, Quat::IDENTITY, Vec2::ONE),
        Err(OpticsError::NonFinite)
    );
    assert_eq!(
        Pane::new(Vec3::ZERO, Quat::from_xyzw(0., 0., 0., 0.), Vec2::ONE),
        Err(OpticsError::Degenerate)
    );
    assert_eq!(
        Pane::new(Vec3::ZERO, Quat::IDENTITY, Vec2::new(-1., 1.)),
        Err(OpticsError::Degenerate)
    );
    let p = Pane::new(Vec3::ZERO, Quat::IDENTITY, Vec2::ONE).unwrap();
    for z in [-1., 0., 0.0001] {
        assert_eq!(
            p.reflect_eye(Vec3::new(0., 0., z)),
            Err(OpticsError::EyeNotInFront)
        );
    }
    assert_eq!(p.reflect_eye(Vec3::NAN), Err(OpticsError::NonFinite));
    assert_eq!(
        Frustum::new(0., -1., 1., -1., 1.),
        Err(OpticsError::Degenerate)
    );
    assert_eq!(
        Frustum::new(1., 1., 1., -1., 1.),
        Err(OpticsError::Degenerate)
    );
    assert_eq!(
        Frustum::new(1., -1., 1., -1., 1.).unwrap().corners_at(-1.),
        Err(OpticsError::Degenerate)
    );
}

#[test]
fn perspective_bound_handles_distance_and_slant() {
    let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(
        std::f32::consts::FRAC_PI_2,
        1.0,
        0.1,
    );
    let screen = UVec2::splat(1600);
    let half = Vec2::new(2.0, 1.2);
    let project = |distance: f32, yaw: f32| {
        projection
            * Mat4::from_rotation_translation(
                Quat::from_rotation_y(yaw),
                Vec3::new(0., 0., -distance),
            )
    };
    let far = pane_pixel_density(project(10., 0.), half, screen).unwrap();
    assert!((far - Vec2::new(320., 192.)).length() < 0.01);
    let close = pane_pixel_density(project(2., 0.), half, screen).unwrap();
    assert!((close - Vec2::new(1600., 960.)).length() < 0.02);
    let slant = project(3., 0.75);
    let bound = pane_pixel_density(slant, half, screen).unwrap();
    let pixel = |u: f32, v: f32| {
        let p = slant * Vec4::new((2. * u - 1.) * half.x, (2. * v - 1.) * half.y, 0., 1.);
        p.truncate().truncate() / p.w * screen.as_vec2() * 0.5
    };
    for i in 0..10 {
        for j in 0..10 {
            let (u, v) = (i as f32 * 0.1, j as f32 * 0.1);
            assert!(pixel(u + 0.001, v).distance(pixel(u, v)) / 0.001 <= bound.x + 1.);
            assert!(pixel(u, v + 0.001).distance(pixel(u, v)) / 0.001 <= bound.y + 1.);
        }
    }
    assert!(pane_pixel_density(project(0.7, 0.75), half, screen).is_none());
    assert!(pane_pixel_density(project(10., 0.), half, UVec2::ZERO).is_none());
    assert!(pane_pixel_density(Mat4::NAN, half, screen).is_none());
}

#[test]
fn hysteresis_conservative_stereo_and_invalid_clock() {
    let mut density = DensityState::default();
    let half_size = UVec2::new(512, 307);
    let far = Vec2::new(320., 192.);
    let near = Vec2::new(432., 265.);
    assert_eq!(density.sample(Some(far), half_size, 0.), TargetScale::Full);
    assert_eq!(
        density.sample(Some(far), half_size, 0.19),
        TargetScale::Full
    );
    assert_eq!(
        density.sample(Some(far), half_size, 0.21),
        TargetScale::Half
    );
    assert_eq!(
        density.sample(Some(Vec2::new(400., 240.)), half_size, 0.22),
        TargetScale::Half
    );
    assert_eq!(
        density.sample(
            stereo_pixel_density([Some(far), Some(near)]),
            half_size,
            0.23
        ),
        TargetScale::Full
    );
    assert_eq!(
        density.sample(Some(far), half_size, 0.24),
        TargetScale::Full
    );
    assert_eq!(
        density.sample(stereo_pixel_density([Some(far), None]), half_size, 0.45),
        TargetScale::Full
    );
    assert_eq!(
        density.sample(Some(far), half_size, 0.46),
        TargetScale::Full
    );
    assert_eq!(
        density.sample(Some(far), half_size, 0.67),
        TargetScale::Half
    );
    assert_eq!(density.sample(Some(far), half_size, 0.1), TargetScale::Full);
    assert_eq!(
        density.sample(Some(Vec2::splat(-1.)), half_size, 0.2),
        TargetScale::Full
    );
    assert_eq!(
        density.sample(Some(far), half_size, f64::NAN),
        TargetScale::Full
    );
    assert!(stereo_pixel_density([Some(Vec2::NAN), Some(far)]).is_none());
}

#[test]
fn capped_texture_is_finite_for_extreme_inputs() {
    assert_eq!(
        texture_size_capped(Vec2::new(2., 2.4), 100., 2048).unwrap(),
        UVec2::new(200, 240)
    );
    let big = texture_size_capped(Vec2::new(2., 2.4), 10_000., 2048).unwrap();
    assert_eq!(big, UVec2::new(1707, 2048));
    assert_eq!(
        texture_size_capped(Vec2::splat(f32::MAX), f32::MAX, 4096).unwrap(),
        UVec2::splat(4096)
    );
    assert_eq!(
        texture_size_capped(Vec2::new(1e-6, 2.), 1., 1).unwrap(),
        UVec2::ONE
    );
    assert_eq!(
        texture_size_capped(Vec2::NAN, 100., 2048),
        Err(OpticsError::NonFinite)
    );
    assert_eq!(
        texture_size_capped(Vec2::ONE, 100., 0),
        Err(OpticsError::Degenerate)
    );
}
