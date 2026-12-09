use nsh_core::keymap::Modifiers;
use nsh_platform_tui::{Input, MouseButton, MouseInput, MouseKind, RunEvent};
use ratatui_crossterm::crossterm::event::{
    Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton as Button, MouseEvent,
    MouseEventKind,
};

fn held(keys: KeyModifiers) -> Modifiers {
    Modifiers {
        ctrl: keys.contains(KeyModifiers::CONTROL),
        alt: keys.contains(KeyModifiers::ALT),
        shift: keys.contains(KeyModifiers::SHIFT),
        cmd: keys.contains(KeyModifiers::SUPER),
        alt_graph: false,
    }
}

fn button(pressed: Button) -> MouseButton {
    match pressed {
        Button::Left => MouseButton::Left,
        Button::Right => MouseButton::Right,
        Button::Middle => MouseButton::Middle,
    }
}

fn key_name(code: KeyCode) -> String {
    let name = match code {
        KeyCode::Char(typed) => return typed.to_string(),
        KeyCode::F(number) => return format!("F{number}"),
        KeyCode::Enter => "Enter",
        KeyCode::Esc => "Escape",
        KeyCode::Tab | KeyCode::BackTab => "Tab",
        KeyCode::Backspace => "Backspace",
        KeyCode::Delete => "Delete",
        KeyCode::Insert => "Insert",
        KeyCode::Home => "Home",
        KeyCode::End => "End",
        KeyCode::PageUp => "PageUp",
        KeyCode::PageDown => "PageDown",
        KeyCode::Left => "ArrowLeft",
        KeyCode::Right => "ArrowRight",
        KeyCode::Up => "ArrowUp",
        KeyCode::Down => "ArrowDown",
        KeyCode::CapsLock => "CapsLock",
        KeyCode::ScrollLock => "ScrollLock",
        KeyCode::NumLock => "NumLock",
        KeyCode::PrintScreen => "PrintScreen",
        KeyCode::Pause => "Pause",
        KeyCode::Menu => "ContextMenu",
        _ => "Unidentified",
    };

    name.to_owned()
}

fn key(pressed: KeyEvent) -> Input {
    let mut modifiers = held(pressed.modifiers);
    if pressed.code == KeyCode::BackTab {
        modifiers.shift = true;
    }

    let name = key_name(pressed.code);
    match pressed.kind {
        KeyEventKind::Repeat => Input::KeyRepeat {
            key: name,
            modifiers,
        },
        KeyEventKind::Press | KeyEventKind::Release => Input::Key {
            key: name,
            modifiers,
            release: pressed.kind == KeyEventKind::Release,
        },
    }
}

fn pointer(moved: MouseEvent) -> Input {
    let mut made = MouseInput::default();
    made.column = moved.column;
    made.row = moved.row;
    made.modifiers = held(moved.modifiers);
    made.kind = match moved.kind {
        MouseEventKind::Down(pressed) => MouseKind::Down(button(pressed)),
        MouseEventKind::Up(pressed) => MouseKind::Up(button(pressed)),
        MouseEventKind::Drag(_) | MouseEventKind::Moved => MouseKind::Move,
        MouseEventKind::ScrollUp => MouseKind::Wheel { x: 0, y: -1 },
        MouseEventKind::ScrollDown => MouseKind::Wheel { x: 0, y: 1 },
        MouseEventKind::ScrollLeft => MouseKind::Wheel { x: -1, y: 0 },
        MouseEventKind::ScrollRight => MouseKind::Wheel { x: 1, y: 0 },
    };

    Input::Mouse(made)
}

pub fn convert(arrived: Event) -> RunEvent {
    match arrived {
        Event::Resize(..) => RunEvent::Redraw,
        Event::FocusGained => RunEvent::Input(Input::Focus(true)),
        Event::FocusLost => RunEvent::Input(Input::Focus(false)),
        Event::Paste(text) => RunEvent::Input(Input::Paste(text)),
        Event::Mouse(moved) => RunEvent::Input(pointer(moved)),
        Event::Key(pressed) => RunEvent::Input(key(pressed)),
    }
}
