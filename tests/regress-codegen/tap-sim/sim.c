#include <stdio.h>
#include "quantum.h"
#include "process_tap_dance.h"
#include GEN
uint16_t now=1000; static uint8_t real,weak; static bool down[256]; static uint8_t lm; static bool ld[256];
uint16_t tap_dance_count(void){return sizeof(tap_dance_actions)/sizeof(*tap_dance_actions);} tap_dance_action_t*tap_dance_get(uint16_t i){return &tap_dance_actions[i];}
uint8_t get_mods(void){return real;} uint8_t get_weak_mods(void){return weak;} uint8_t get_oneshot_mods(void){return 0;}
void add_mods(uint8_t m){real|=m;} void del_mods(uint8_t m){real&=~m;} void add_weak_mods(uint8_t m){weak|=m;} void del_weak_mods(uint8_t m){weak&=~m;} void clear_weak_mods(void){weak=0;}
static const char*nm(int k,bool s){switch(k){case KC_9:return s?"(":"9";case KC_0:return s?")":"0";case KC_LBRC:return s?"{":"[";case KC_RBRC:return s?"}":"]";case KC_A:return s?"A":"a";}return "?";}
static void out(const char*s){fputs(s,stdout);}
void send_keyboard_report(void){uint8_t m=real|weak; for(int k=0;k<224;k++) if(down[k]&&!ld[k]) out(nm(k,m&0x22)); memcpy(ld,down,256); lm=m;}
static bool ismod(uint8_t c){return c>=0xE0;}
static uint8_t xm(uint16_t c){return (c>>8)&2?2:0;}
void register_code16(uint16_t c){uint8_t k=c; if(ismod(k)){real|=1<<(k-0xE0);send_keyboard_report();return;} if(xm(c)){weak|=xm(c);send_keyboard_report();} if(down[k]){down[k]=0;send_keyboard_report();} down[k]=1;send_keyboard_report();}
void unregister_code16(uint16_t c){uint8_t k=c; if(ismod(k)){real&=~(1<<(k-0xE0));send_keyboard_report();return;} down[k]=0;send_keyboard_report(); if(xm(c)){weak&=~xm(c);send_keyboard_report();}}
void tap_code16(uint16_t c){register_code16(c);unregister_code16(c);}
static void run(int ms){while(ms--){now++;tap_dance_task();}}
static void key(uint16_t kc,bool p){keyrecord_t r={{p}}; if(p)preprocess_tap_dance(kc,&r); if(p)clear_weak_mods(); if(kc>=QK_TAP_DANCE)process_tap_dance(kc,&r); else p?register_code16(kc):unregister_code16(kc);}
#define T(name,want,...) printf("%-34s want %-3s got ",name,want); __VA_ARGS__; run(400); if(real|weak)printf(" (mods stuck %02x)",real|weak); puts("");
void layer_move(uint8_t l){}
int main(void){for(int i=0;i<2;i++){uint16_t k=TD(i);const char*a=i?")":"(",*d=i?"]":"[";char q[8];snprintf(q,8,"%sa",a);
 printf("-- %s Shift\n",i?"right":"left");
 T("tap",a, key(k,1);run(50);key(k,0));
 T("double tap",d, key(k,1);run(50);key(k,0);run(60);key(k,1);run(50);key(k,0));
 T("hold 300 ms + a","A", key(k,1);run(300);key(KC_A,1);run(40);key(KC_A,0);run(40);key(k,0));
 T("hold, a after 50 ms","A", key(k,1);run(50);key(KC_A,1);run(40);key(KC_A,0);run(40);key(k,0));
 T("tap, a after 100 ms",q, key(k,1);run(50);key(k,0);run(100);key(KC_A,1);run(40);key(KC_A,0));
}}
