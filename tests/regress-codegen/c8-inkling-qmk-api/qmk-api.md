
## The QMK API (real lines of the current source)
From quantum/process_keycode/process_tap_dance.h of qmk/qmk_firmware, commit 8994cbebf5, copied as they are:

```c
typedef struct {
    uint16_t interrupting_keycode;
    uint8_t  count;
    uint8_t  weak_mods;
#ifndef NO_ACTION_ONESHOT
    uint8_t oneshot_mods;
#endif
    bool    pressed : 1;
    bool    finished : 1;
    bool    interrupted : 1;
    bool    in_use : 1;
    uint8_t index;
} tap_dance_state_t;

typedef void (*tap_dance_user_fn_t)(tap_dance_state_t *state, void *user_data);

typedef struct tap_dance_action_t {
    struct {
        tap_dance_user_fn_t on_each_tap;
        tap_dance_user_fn_t on_dance_finished;
        tap_dance_user_fn_t on_reset;
        tap_dance_user_fn_t on_each_release;
    } fn;
    void *user_data;
} tap_dance_action_t;

#define ACTION_TAP_DANCE_FN_ADVANCED(user_fn_on_each_tap, user_fn_on_dance_finished, user_fn_on_dance_reset) \
    {                                                                                                        \
        .fn        = {user_fn_on_each_tap, user_fn_on_dance_finished, user_fn_on_dance_reset, NULL},         \
        .user_data = NULL,                                                                                   \
    }
```
