//! A toplevel that unmaps itself with a NULL buffer has to be configured again before it
//! may attach another buffer. Gamescope does this whenever it has no focused window.

use crate::tests::fixture::Fixture;
use smithay::wayland::seat::WaylandFocus;
use test_log::test;

fn has_keyboard_focus(f: &Fixture, idx: usize) -> bool {
    let focus = f.server.seat.get_keyboard().unwrap().current_focus();
    let window = f.server.space.elements().nth(idx);
    match (focus, window) {
        (Some(focus), Some(window)) => focus.wl_surface() == window.wl_surface(),
        _ => false,
    }
}

#[test]
fn unmapped_window_is_configured_and_mapped_again() {
    let mut f = Fixture::new();
    f.create_window(320, 240);
    assert_eq!(f.server.space.elements().count(), 1);

    // More than once: gamescope unmaps every time its focus goes away.
    for _ in 0..3 {
        let configures = f.client.configures_of(0).len();

        f.client.unmap_window(0);
        f.round_trip();
        assert_eq!(f.server.space.elements().count(), 0);
        assert!(
            f.server
                .seat
                .get_keyboard()
                .unwrap()
                .current_focus()
                .is_none(),
            "an unmapped window must not keep keyboard focus"
        );
        assert_eq!(
            f.client.configures_of(0).len(),
            configures,
            "the configure answers the next initial commit, not the unmap"
        );

        f.client.commit_window(0);
        f.round_trip();
        assert_eq!(f.client.configures_of(0).len(), configures + 1);

        f.client.setup_window_at(0, 320, 240);
        f.round_trip();
        f.round_trip();
        assert_eq!(f.server.space.elements().count(), 1);
        assert!(f.server.pending_windows.is_empty());
        assert!(has_keyboard_focus(&f, 0));
    }
}

#[test]
fn unmapping_one_window_leaves_the_other_mapped_and_focused() {
    let mut f = Fixture::new();
    f.create_window(320, 240);
    f.create_window(320, 240);
    assert_eq!(f.server.space.elements().count(), 2);

    f.client.unmap_window(1);
    f.round_trip();
    assert_eq!(f.server.space.elements().count(), 1);
    assert!(has_keyboard_focus(&f, 0));
}

#[test]
fn window_destroyed_while_unmapped_is_dropped() {
    let mut f = Fixture::new();
    f.create_window(320, 240);

    f.client.unmap_window(0);
    f.round_trip();
    assert_eq!(f.server.pending_windows.len(), 1);

    f.client.destroy_window_at(0);
    f.round_trip();
    assert!(f.server.pending_windows.is_empty());
}
