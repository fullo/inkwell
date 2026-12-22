// minimal stand-ins for what process_tap_dance.c needs; register/unregister/tap_code16 as in QMK's quantum.c, action.c, action_util.c
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef struct { struct { bool pressed; } event; } keyrecord_t;
#define KC_A 4
#define KC_9 0x26
#define KC_0 0x27
#define KC_LBRC 0x2F
#define KC_RBRC 0x30
#define KC_LSFT 0xE1
#define KC_RSFT 0xE5
#define S(k) (0x0200|(k))
#define KC_LPRN S(KC_9)
#define KC_RPRN S(KC_0)
#define QK_TAP_DANCE 0x5700
#define QK_TAP_DANCE_MAX 0x57FF
#define TD(n) (QK_TAP_DANCE|(n))
#define QK_TAP_DANCE_GET_INDEX(k) ((k)&0xFF)
#define TAPPING_TERM 200
#define GET_TAPPING_TERM(k,r) TAPPING_TERM
#define TAP_CODE_DELAY 0
extern uint16_t now;
static inline uint16_t timer_read(void){return now;}
static inline uint16_t timer_elapsed(uint16_t t){return (uint16_t)(now-t);}
static inline void wait_ms(int x){(void)x;}
uint8_t get_mods(void),get_weak_mods(void),get_oneshot_mods(void);
void add_mods(uint8_t),del_mods(uint8_t),add_weak_mods(uint8_t),del_weak_mods(uint8_t),clear_weak_mods(void),send_keyboard_report(void);
void register_code16(uint16_t),unregister_code16(uint16_t),tap_code16(uint16_t);
