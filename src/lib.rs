//! Engine-independent math for rectangular planar reflections.
//!
//! A pane faces its local +Z. Local +X is right and +Y is up. View space
//! is right-handed, looking down -Z, with an infinite far plane and reverse
//! depth in `[0, 1]`. The physical pane itself is the near-clip plane.
//! Consequently the pane's +X maps to view -X; flip U when sampling the
//! reflection texture on the pane. No graphics backend or headset is needed.
//!
//! Calculate a view for each eye independently. This crate does not create
//! render targets, select object layers, or guarantee GPU performance.
//!
//! ```
//! use planar_optics::{Pane, Quat, Vec2, Vec3};
//!
//! let pane = Pane::new(Vec3::ZERO, Quat::IDENTITY, Vec2::new(1.0, 0.6))?;
//! let view = pane.reflect_eye(Vec3::new(0.03, 0.1, 2.0))?;
//! assert!((view.reflected_eye().z + 2.0).abs() < 1e-6);
//! # Ok::<(), planar_optics::OpticsError>(())
//! ```

#![forbid(unsafe_code)]

pub use glam::{Mat4, Quat, UVec2, Vec2, Vec3, Vec4};
use std::fmt;

/// Why an optical calculation cannot safely produce a finite result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpticsError {
    /// Nonfinite input or a calculation outside representable range.
    NonFinite,
    /// A pane size, orientation, frustum or viewport is degenerate.
    Degenerate,
    /// The eye is behind or too close to the front of the pane (1 mm minimum).
    EyeNotInFront,
    /// A subview falls outside its full viewport.
    SubviewOutOfBounds,
}

impl fmt::Display for OpticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NonFinite => "nonfinite or unrepresentable optics calculation",
            Self::Degenerate => "degenerate optical geometry",
            Self::EyeNotInFront => "eye is not at least 1 mm in front of the pane",
            Self::SubviewOutOfBounds => "subview is outside the viewport",
        })
    }
}

impl std::error::Error for OpticsError {}

/// A rectangular plane in world space. Dimensions are physical half-extents;
/// incorporate world scale into these extents before constructing the pane.
/// Shear, negative orientation scales and curved surfaces are not supported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pane {
    origin: Vec3,
    rotation: Quat,
    half: Vec2,
}

impl Pane {
    /// Create a pane from its center, orientation and positive half-extents.
    /// Finite non-unit orientations are normalized.
    pub fn new(origin: Vec3, rotation: Quat, half: Vec2) -> Result<Self, OpticsError> {
        if !origin.is_finite() || !rotation.is_finite() || !half.is_finite() {
            return Err(OpticsError::NonFinite);
        }
        let length_squared = rotation.length_squared();
        if !length_squared.is_finite() {
            return Err(OpticsError::NonFinite);
        }
        if length_squared <= 1e-12 || half.min_element() <= 0.0 {
            return Err(OpticsError::Degenerate);
        }
        Ok(Self {
            origin,
            rotation: rotation.normalize(),
            half,
        })
    }

    /// Center of the pane.
    pub fn origin(self) -> Vec3 {
        self.origin
    }

    /// Unit orientation of the pane.
    pub fn rotation(self) -> Quat {
        self.rotation
    }

    /// Positive physical half-extents.
    pub fn half_extents(self) -> Vec2 {
        self.half
    }

    /// Front-facing unit normal.
    pub fn normal(self) -> Vec3 {
        self.rotation * Vec3::Z
    }

    /// Transform pane-local coordinates into world coordinates.
    pub fn local_to_world(self, point: Vec3) -> Vec3 {
        self.origin + self.rotation * point
    }

    /// Build a pane-local-to-world transform; physical extents are separate.
    pub fn world_from_pane(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.origin)
    }

    /// Reflect one eye across the pane and construct an off-axis frustum.
    pub fn reflect_eye(self, eye: Vec3) -> Result<ReflectionView, OpticsError> {
        if !eye.is_finite() {
            return Err(OpticsError::NonFinite);
        }
        let local = self.rotation.conjugate() * (eye - self.origin);
        if !local.is_finite() {
            return Err(OpticsError::NonFinite);
        }
        if local.z < 1e-3 {
            return Err(OpticsError::EyeNotInFront);
        }
        let reflected_eye = eye - 2.0 * local.z * self.normal();
        let frustum = Frustum::new(
            local.z,
            local.x - self.half.x,
            local.x + self.half.x,
            -self.half.y - local.y,
            self.half.y - local.y,
        )?;
        // Camera right and backwards are flipped relative to the pane.
        // This is a proper right-handed camera orientation, not a reflection
        // matrix: normal points through the physical pane.
        let right = self.rotation * -Vec3::X;
        let up = self.rotation * Vec3::Y;
        let backward = self.rotation * -Vec3::Z;
        let world_from_view = Mat4::from_cols(
            right.extend(0.0),
            up.extend(0.0),
            backward.extend(0.0),
            reflected_eye.extend(1.0),
        );
        let view_from_world = world_from_view.inverse();
        let clip = frustum.clip_from_view() * view_from_world;
        if !reflected_eye.is_finite()
            || !world_from_view.is_finite()
            || !view_from_world.is_finite()
            || !clip.is_finite()
        {
            return Err(OpticsError::NonFinite);
        }
        Ok(ReflectionView {
            reflected_eye,
            world_from_view,
            view_from_world,
            frustum,
        })
    }

    /// Independently reflect both eye positions. Fails if either view is invalid.
    pub fn reflect_stereo(self, eyes: [Vec3; 2]) -> Result<[ReflectionView; 2], OpticsError> {
        Ok([self.reflect_eye(eyes[0])?, self.reflect_eye(eyes[1])?])
    }
}

/// Validated asymmetric rectangular frustum at the physical near plane.
/// Distance is positive; viewed points in front of the camera have negative Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frustum {
    near: f32,
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
}

impl Frustum {
    /// Construct from near distance and the four bounds measured at that distance.
    pub fn new(
        near: f32,
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
    ) -> Result<Self, OpticsError> {
        if [near, left, right, bottom, top]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(OpticsError::NonFinite);
        }
        if near <= 0.0 || left >= right || bottom >= top {
            return Err(OpticsError::Degenerate);
        }
        let out = Self {
            near,
            left,
            right,
            bottom,
            top,
        };
        let matrix = out.clip_from_view();
        if !matrix.is_finite() {
            return Err(OpticsError::NonFinite);
        }
        if matrix.x_axis.x <= 0.0 || matrix.y_axis.y <= 0.0 {
            return Err(OpticsError::Degenerate);
        }
        Ok(out)
    }

    /// Positive distance to near plane.
    pub fn near(self) -> f32 {
        self.near
    }

    /// Bounds ordered left, right, bottom, top, in view coordinates at the near plane.
    pub fn bounds(self) -> [f32; 4] {
        [self.left, self.right, self.bottom, self.top]
    }

    /// Reverse-Z, `[0, 1]` clip-depth, infinite-far perspective matrix.
    /// Points on the physical pane have depth 1.
    pub fn clip_from_view(self) -> Mat4 {
        // Evaluate ratios in f64 to avoid intermediate overflow.
        let [l, r, b, t] = self.bounds().map(f64::from);
        let n = f64::from(self.near);
        let (w, h) = (r - l, t - b);
        Mat4::from_cols(
            Vec4::new((2.0 * n / w) as f32, 0.0, 0.0, 0.0),
            Vec4::new(0.0, (2.0 * n / h) as f32, 0.0, 0.0),
            Vec4::new(((r + l) / w) as f32, ((t + b) / h) as f32, 0.0, -1.0),
            Vec4::new(0.0, 0.0, self.near, 0.0),
        )
    }

    /// Crop to a pixel-aligned region where the origin is top left, Y goes down.
    /// All dimensions must be nonzero; the rectangle must fit in the full viewport.
    pub fn crop(self, full: UVec2, offset: UVec2, size: UVec2) -> Result<Self, OpticsError> {
        if full.min_element() == 0 || size.min_element() == 0 {
            return Err(OpticsError::Degenerate);
        }
        let x1 = offset
            .x
            .checked_add(size.x)
            .ok_or(OpticsError::SubviewOutOfBounds)?;
        let y1 = offset
            .y
            .checked_add(size.y)
            .ok_or(OpticsError::SubviewOutOfBounds)?;
        if x1 > full.x || y1 > full.y {
            return Err(OpticsError::SubviewOutOfBounds);
        }
        let [l, r, b, t] = self.bounds().map(f64::from);
        let interp = |a: f64, b: f64, n: u32, d: u32| -> f32 {
            (a + (b - a) * f64::from(n) / f64::from(d)) as f32
        };
        Self::new(
            self.near,
            interp(l, r, offset.x, full.x),
            interp(l, r, x1, full.x),
            interp(b, t, full.y - y1, full.y),
            interp(b, t, full.y - offset.y, full.y),
        )
    }

    /// Four corners in view space at a positive distance.
    /// Order: bottom-right, top-right, top-left, bottom-left.
    pub fn corners_at(self, distance: f32) -> Result<[Vec3; 4], OpticsError> {
        if !distance.is_finite() {
            return Err(OpticsError::NonFinite);
        }
        if distance <= 0.0 {
            return Err(OpticsError::Degenerate);
        }
        let s = f64::from(distance) / f64::from(self.near);
        let scale = |v: f32| (f64::from(v) * s) as f32;
        let (l, r, b, t) = (
            scale(self.left),
            scale(self.right),
            scale(self.bottom),
            scale(self.top),
        );
        let corners = [
            Vec3::new(r, b, -distance),
            Vec3::new(r, t, -distance),
            Vec3::new(l, t, -distance),
            Vec3::new(l, b, -distance),
        ];
        if corners.iter().any(|c| !c.is_finite()) {
            return Err(OpticsError::NonFinite);
        }
        Ok(corners)
    }
}

/// One reflected camera and its exact off-axis projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionView {
    reflected_eye: Vec3,
    world_from_view: Mat4,
    view_from_world: Mat4,
    frustum: Frustum,
}

impl ReflectionView {
    /// Reflected camera position.
    pub fn reflected_eye(self) -> Vec3 {
        self.reflected_eye
    }
    /// Camera pose matrix in world space.
    pub fn world_from_view(self) -> Mat4 {
        self.world_from_view
    }
    /// Inverse camera pose.
    pub fn view_from_world(self) -> Mat4 {
        self.view_from_world
    }
    /// Exact frustum of the reflected camera.
    pub fn frustum(self) -> Frustum {
        self.frustum
    }
    /// Matrix for projecting world-space geometry directly into homogeneous clip space.
    pub fn clip_from_world(self) -> Mat4 {
        self.frustum.clip_from_view() * self.view_from_world
    }
}

/// Choose an aspect-preserving texture extent with a longest-side cap (pixels).
/// Very small dimensions are clamped to one pixel. Reject invalid inputs.
pub fn texture_size_capped(
    size: Vec2,
    pixels_per_metre: f32,
    cap: u32,
) -> Result<UVec2, OpticsError> {
    if !size.is_finite() || !pixels_per_metre.is_finite() {
        return Err(OpticsError::NonFinite);
    }
    if size.min_element() <= 0.0 || pixels_per_metre <= 0.0 || cap == 0 {
        return Err(OpticsError::Degenerate);
    }
    let (x, y) = (
        f64::from(size.x) * f64::from(pixels_per_metre),
        f64::from(size.y) * f64::from(pixels_per_metre),
    );
    let scale = (f64::from(cap) / x.max(y)).min(1.0);
    Ok(UVec2::new(
        (x * scale).round().clamp(1.0, f64::from(cap)) as u32,
        (y * scale).round().clamp(1.0, f64::from(cap)) as u32,
    ))
}

/// Conservative upper bound on eye-pixel demand along horizontal and vertical
/// normalized pane UV axes. The input matrix projects pane-local coordinates
/// into the eye's homogeneous clip space (with `[0,1]` clip depth).
///
/// This intentionally does not reduce the result when part of the pane is
/// outside the screen. Returns None if the pane crosses the near/far plane,
/// is invalid, or is very close (clip W <= 0.06); callers should keep full
/// resolution in uncertain cases. The largest homogeneous derivative
/// numerator over each edge pair and the minimum corner W squared yield
/// a conservative bound even at oblique viewing angles.
pub fn pane_pixel_density(clip_from_pane: Mat4, half: Vec2, viewport: UVec2) -> Option<Vec2> {
    if !clip_from_pane.is_finite()
        || !half.is_finite()
        || half.min_element() <= 0.0
        || viewport.min_element() == 0
    {
        return None;
    }
    let clips = [
        Vec4::new(-half.x, -half.y, 0.0, 1.0),
        Vec4::new(half.x, -half.y, 0.0, 1.0),
        Vec4::new(-half.x, half.y, 0.0, 1.0),
        Vec4::new(half.x, half.y, 0.0, 1.0),
    ]
    .map(|p| clip_from_pane * p);
    if clips
        .iter()
        .any(|c| !c.is_finite() || c.w <= 0.06 || c.z < 0.0 || c.z > c.w)
    {
        return None;
    }
    let min_w = clips
        .iter()
        .map(|c| f64::from(c.w))
        .fold(f64::INFINITY, f64::min);
    let px = f64::from(viewport.x) * 0.5 / (min_w * min_w);
    let py = f64::from(viewport.y) * 0.5 / (min_w * min_w);
    let edge = |a: usize, b: usize| {
        let a = clips[a].to_array().map(f64::from);
        let b = clips[b].to_array().map(f64::from);
        ((b[0] * a[3] - a[0] * b[3]) * px).hypot((b[1] * a[3] - a[1] * b[3]) * py)
    };
    let size = Vec2::new(
        edge(0, 1).max(edge(2, 3)) as f32,
        edge(0, 2).max(edge(1, 3)) as f32,
    );
    (size.is_finite() && size.min_element() > 0.0).then_some(size)
}

/// Combine both eye demands, keeping an uncertain eye as an uncertain result.
pub fn stereo_pixel_density(eyes: [Option<Vec2>; 2]) -> Option<Vec2> {
    let [a, b] = eyes;
    let (a, b) = (a?, b?);
    if !a.is_finite() || !b.is_finite() || a.min_element() <= 0.0 || b.min_element() <= 0.0 {
        return None;
    }
    Some(a.max(b))
}

/// Conservative choice of full-sized or half-resolution render target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TargetScale {
    /// Full texture extent.
    #[default]
    Full,
    /// Half texture extent.
    Half,
}

/// Two-level target-resolution policy with hysteresis. Enters half after
/// 200 ms below 70% of the half extent, retains it below 85%; an uncertain,
/// more demanding or invalid input yields immediately to full resolution.
/// Sample times are monotonic seconds in any caller-chosen time domain.
#[derive(Clone, Copy, Debug, Default)]
pub struct DensityState {
    scale: TargetScale,
    small_since: Option<f64>,
    last_time: Option<f64>,
}

impl DensityState {
    /// Current target choice.
    pub fn scale(&self) -> TargetScale {
        self.scale
    }

    /// Clear dwell state and return to full.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Evaluate combined eye demand against the actual chosen half-sized target.
    pub fn sample(&mut self, density: Option<Vec2>, half_extent: UVec2, now: f64) -> TargetScale {
        if !now.is_finite()
            || self.last_time.is_some_and(|t| now < t)
            || half_extent.min_element() == 0
        {
            self.reset();
            return self.scale;
        }
        self.last_time = Some(now);
        let threshold = if self.scale == TargetScale::Half {
            0.85
        } else {
            0.70
        };
        let fits = density.is_some_and(|d| {
            d.is_finite()
                && d.min_element() > 0.0
                && d.cmple(half_extent.as_vec2() * threshold).all()
        });
        if !fits {
            self.scale = TargetScale::Full;
            self.small_since = None;
        } else if self.scale == TargetScale::Full {
            let since = *self.small_since.get_or_insert(now);
            if now - since >= 0.20 {
                self.scale = TargetScale::Half;
            }
        }
        self.scale
    }
}
