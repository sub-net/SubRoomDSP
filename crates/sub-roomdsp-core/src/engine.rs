//! Runtime-width GFDN wrapper so bindings can load any valid `4..=64` line preset.

use alloc::boxed::Box;

use crate::decoder::HoaDecoder;
use crate::gfdn::{CoupledGfdn, MatrixKind, ReverbSceneParams};
use crate::hoa::HoaOrder;
use crate::srd1::{apply_room_preset, RoomPreset};
use crate::{RoomError, MAX_DELAY_LINES, MAX_ENGINE_DELAY_BUF};

/// Coupled GFDN whose delay-line count is chosen at runtime (`4..=64`).
pub enum RuntimeGfdn {
    L4(Box<CoupledGfdn<4, MAX_ENGINE_DELAY_BUF>>),
    L5(Box<CoupledGfdn<5, MAX_ENGINE_DELAY_BUF>>),
    L6(Box<CoupledGfdn<6, MAX_ENGINE_DELAY_BUF>>),
    L7(Box<CoupledGfdn<7, MAX_ENGINE_DELAY_BUF>>),
    L8(Box<CoupledGfdn<8, MAX_ENGINE_DELAY_BUF>>),
    L9(Box<CoupledGfdn<9, MAX_ENGINE_DELAY_BUF>>),
    L10(Box<CoupledGfdn<10, MAX_ENGINE_DELAY_BUF>>),
    L11(Box<CoupledGfdn<11, MAX_ENGINE_DELAY_BUF>>),
    L12(Box<CoupledGfdn<12, MAX_ENGINE_DELAY_BUF>>),
    L13(Box<CoupledGfdn<13, MAX_ENGINE_DELAY_BUF>>),
    L14(Box<CoupledGfdn<14, MAX_ENGINE_DELAY_BUF>>),
    L15(Box<CoupledGfdn<15, MAX_ENGINE_DELAY_BUF>>),
    L16(Box<CoupledGfdn<16, MAX_ENGINE_DELAY_BUF>>),
    L17(Box<CoupledGfdn<17, MAX_ENGINE_DELAY_BUF>>),
    L18(Box<CoupledGfdn<18, MAX_ENGINE_DELAY_BUF>>),
    L19(Box<CoupledGfdn<19, MAX_ENGINE_DELAY_BUF>>),
    L20(Box<CoupledGfdn<20, MAX_ENGINE_DELAY_BUF>>),
    L21(Box<CoupledGfdn<21, MAX_ENGINE_DELAY_BUF>>),
    L22(Box<CoupledGfdn<22, MAX_ENGINE_DELAY_BUF>>),
    L23(Box<CoupledGfdn<23, MAX_ENGINE_DELAY_BUF>>),
    L24(Box<CoupledGfdn<24, MAX_ENGINE_DELAY_BUF>>),
    L25(Box<CoupledGfdn<25, MAX_ENGINE_DELAY_BUF>>),
    L26(Box<CoupledGfdn<26, MAX_ENGINE_DELAY_BUF>>),
    L27(Box<CoupledGfdn<27, MAX_ENGINE_DELAY_BUF>>),
    L28(Box<CoupledGfdn<28, MAX_ENGINE_DELAY_BUF>>),
    L29(Box<CoupledGfdn<29, MAX_ENGINE_DELAY_BUF>>),
    L30(Box<CoupledGfdn<30, MAX_ENGINE_DELAY_BUF>>),
    L31(Box<CoupledGfdn<31, MAX_ENGINE_DELAY_BUF>>),
    L32(Box<CoupledGfdn<32, MAX_ENGINE_DELAY_BUF>>),
    L33(Box<CoupledGfdn<33, MAX_ENGINE_DELAY_BUF>>),
    L34(Box<CoupledGfdn<34, MAX_ENGINE_DELAY_BUF>>),
    L35(Box<CoupledGfdn<35, MAX_ENGINE_DELAY_BUF>>),
    L36(Box<CoupledGfdn<36, MAX_ENGINE_DELAY_BUF>>),
    L37(Box<CoupledGfdn<37, MAX_ENGINE_DELAY_BUF>>),
    L38(Box<CoupledGfdn<38, MAX_ENGINE_DELAY_BUF>>),
    L39(Box<CoupledGfdn<39, MAX_ENGINE_DELAY_BUF>>),
    L40(Box<CoupledGfdn<40, MAX_ENGINE_DELAY_BUF>>),
    L41(Box<CoupledGfdn<41, MAX_ENGINE_DELAY_BUF>>),
    L42(Box<CoupledGfdn<42, MAX_ENGINE_DELAY_BUF>>),
    L43(Box<CoupledGfdn<43, MAX_ENGINE_DELAY_BUF>>),
    L44(Box<CoupledGfdn<44, MAX_ENGINE_DELAY_BUF>>),
    L45(Box<CoupledGfdn<45, MAX_ENGINE_DELAY_BUF>>),
    L46(Box<CoupledGfdn<46, MAX_ENGINE_DELAY_BUF>>),
    L47(Box<CoupledGfdn<47, MAX_ENGINE_DELAY_BUF>>),
    L48(Box<CoupledGfdn<48, MAX_ENGINE_DELAY_BUF>>),
    L49(Box<CoupledGfdn<49, MAX_ENGINE_DELAY_BUF>>),
    L50(Box<CoupledGfdn<50, MAX_ENGINE_DELAY_BUF>>),
    L51(Box<CoupledGfdn<51, MAX_ENGINE_DELAY_BUF>>),
    L52(Box<CoupledGfdn<52, MAX_ENGINE_DELAY_BUF>>),
    L53(Box<CoupledGfdn<53, MAX_ENGINE_DELAY_BUF>>),
    L54(Box<CoupledGfdn<54, MAX_ENGINE_DELAY_BUF>>),
    L55(Box<CoupledGfdn<55, MAX_ENGINE_DELAY_BUF>>),
    L56(Box<CoupledGfdn<56, MAX_ENGINE_DELAY_BUF>>),
    L57(Box<CoupledGfdn<57, MAX_ENGINE_DELAY_BUF>>),
    L58(Box<CoupledGfdn<58, MAX_ENGINE_DELAY_BUF>>),
    L59(Box<CoupledGfdn<59, MAX_ENGINE_DELAY_BUF>>),
    L60(Box<CoupledGfdn<60, MAX_ENGINE_DELAY_BUF>>),
    L61(Box<CoupledGfdn<61, MAX_ENGINE_DELAY_BUF>>),
    L62(Box<CoupledGfdn<62, MAX_ENGINE_DELAY_BUF>>),
    L63(Box<CoupledGfdn<63, MAX_ENGINE_DELAY_BUF>>),
    L64(Box<CoupledGfdn<64, MAX_ENGINE_DELAY_BUF>>),
}

#[inline(never)]
fn boxed_gfdn<const N: usize>() -> Box<CoupledGfdn<N, MAX_ENGINE_DELAY_BUF>> {
    Box::new(CoupledGfdn::<N, MAX_ENGINE_DELAY_BUF>::new())
}

#[inline(never)]
fn next_box<const N: usize, const CH: usize, const MAX_TAPS: usize>(
    decoder: &mut Box<HoaDecoder<CH, MAX_TAPS>>,
    preset: &RoomPreset,
    sample_rate_hz: f32,
) -> Result<Box<CoupledGfdn<N, MAX_ENGINE_DELAY_BUF>>, RoomError> {
    let mut next = boxed_gfdn::<N>();
    apply_room_preset(&mut next, decoder, preset, sample_rate_hz)?;
    Ok(next)
}

trait IntoRuntime {
    fn into_runtime(self) -> RuntimeGfdn;
}

impl IntoRuntime for Box<CoupledGfdn<4, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L4(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<5, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L5(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<6, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L6(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<7, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L7(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<8, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L8(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<9, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L9(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<10, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L10(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<11, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L11(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<12, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L12(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<13, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L13(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<14, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L14(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<15, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L15(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<16, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L16(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<17, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L17(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<18, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L18(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<19, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L19(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<20, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L20(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<21, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L21(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<22, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L22(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<23, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L23(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<24, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L24(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<25, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L25(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<26, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L26(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<27, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L27(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<28, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L28(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<29, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L29(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<30, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L30(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<31, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L31(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<32, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L32(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<33, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L33(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<34, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L34(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<35, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L35(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<36, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L36(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<37, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L37(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<38, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L38(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<39, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L39(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<40, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L40(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<41, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L41(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<42, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L42(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<43, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L43(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<44, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L44(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<45, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L45(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<46, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L46(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<47, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L47(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<48, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L48(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<49, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L49(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<50, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L50(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<51, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L51(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<52, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L52(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<53, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L53(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<54, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L54(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<55, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L55(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<56, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L56(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<57, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L57(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<58, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L58(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<59, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L59(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<60, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L60(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<61, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L61(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<62, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L62(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<63, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L63(self)
    }
}
impl IntoRuntime for Box<CoupledGfdn<64, MAX_ENGINE_DELAY_BUF>> {
    fn into_runtime(self) -> RuntimeGfdn {
        RuntimeGfdn::L64(self)
    }
}

#[inline(never)]
fn apply_n<const N: usize, const CH: usize, const MAX_TAPS: usize>(
    gfdn: &mut RuntimeGfdn,
    decoder: &mut Box<HoaDecoder<CH, MAX_TAPS>>,
    preset: &RoomPreset,
    sample_rate_hz: f32,
) -> Result<(), RoomError>
where
    Box<CoupledGfdn<N, MAX_ENGINE_DELAY_BUF>>: IntoRuntime,
{
    let next = next_box::<N, CH, MAX_TAPS>(decoder, preset, sample_rate_hz)?;
    *gfdn = next.into_runtime();
    Ok(())
}

impl RuntimeGfdn {
    /// Construct an unconfigured engine with `n` delay lines.
    pub fn new(n: usize) -> Result<Self, RoomError> {
        if !(4..=MAX_DELAY_LINES).contains(&n) {
            return Err(RoomError::InvalidDelayConfig);
        }
        match n {
            4 => Ok(Self::L4(boxed_gfdn::<4>())),
            5 => Ok(Self::L5(boxed_gfdn::<5>())),
            6 => Ok(Self::L6(boxed_gfdn::<6>())),
            7 => Ok(Self::L7(boxed_gfdn::<7>())),
            8 => Ok(Self::L8(boxed_gfdn::<8>())),
            9 => Ok(Self::L9(boxed_gfdn::<9>())),
            10 => Ok(Self::L10(boxed_gfdn::<10>())),
            11 => Ok(Self::L11(boxed_gfdn::<11>())),
            12 => Ok(Self::L12(boxed_gfdn::<12>())),
            13 => Ok(Self::L13(boxed_gfdn::<13>())),
            14 => Ok(Self::L14(boxed_gfdn::<14>())),
            15 => Ok(Self::L15(boxed_gfdn::<15>())),
            16 => Ok(Self::L16(boxed_gfdn::<16>())),
            17 => Ok(Self::L17(boxed_gfdn::<17>())),
            18 => Ok(Self::L18(boxed_gfdn::<18>())),
            19 => Ok(Self::L19(boxed_gfdn::<19>())),
            20 => Ok(Self::L20(boxed_gfdn::<20>())),
            21 => Ok(Self::L21(boxed_gfdn::<21>())),
            22 => Ok(Self::L22(boxed_gfdn::<22>())),
            23 => Ok(Self::L23(boxed_gfdn::<23>())),
            24 => Ok(Self::L24(boxed_gfdn::<24>())),
            25 => Ok(Self::L25(boxed_gfdn::<25>())),
            26 => Ok(Self::L26(boxed_gfdn::<26>())),
            27 => Ok(Self::L27(boxed_gfdn::<27>())),
            28 => Ok(Self::L28(boxed_gfdn::<28>())),
            29 => Ok(Self::L29(boxed_gfdn::<29>())),
            30 => Ok(Self::L30(boxed_gfdn::<30>())),
            31 => Ok(Self::L31(boxed_gfdn::<31>())),
            32 => Ok(Self::L32(boxed_gfdn::<32>())),
            33 => Ok(Self::L33(boxed_gfdn::<33>())),
            34 => Ok(Self::L34(boxed_gfdn::<34>())),
            35 => Ok(Self::L35(boxed_gfdn::<35>())),
            36 => Ok(Self::L36(boxed_gfdn::<36>())),
            37 => Ok(Self::L37(boxed_gfdn::<37>())),
            38 => Ok(Self::L38(boxed_gfdn::<38>())),
            39 => Ok(Self::L39(boxed_gfdn::<39>())),
            40 => Ok(Self::L40(boxed_gfdn::<40>())),
            41 => Ok(Self::L41(boxed_gfdn::<41>())),
            42 => Ok(Self::L42(boxed_gfdn::<42>())),
            43 => Ok(Self::L43(boxed_gfdn::<43>())),
            44 => Ok(Self::L44(boxed_gfdn::<44>())),
            45 => Ok(Self::L45(boxed_gfdn::<45>())),
            46 => Ok(Self::L46(boxed_gfdn::<46>())),
            47 => Ok(Self::L47(boxed_gfdn::<47>())),
            48 => Ok(Self::L48(boxed_gfdn::<48>())),
            49 => Ok(Self::L49(boxed_gfdn::<49>())),
            50 => Ok(Self::L50(boxed_gfdn::<50>())),
            51 => Ok(Self::L51(boxed_gfdn::<51>())),
            52 => Ok(Self::L52(boxed_gfdn::<52>())),
            53 => Ok(Self::L53(boxed_gfdn::<53>())),
            54 => Ok(Self::L54(boxed_gfdn::<54>())),
            55 => Ok(Self::L55(boxed_gfdn::<55>())),
            56 => Ok(Self::L56(boxed_gfdn::<56>())),
            57 => Ok(Self::L57(boxed_gfdn::<57>())),
            58 => Ok(Self::L58(boxed_gfdn::<58>())),
            59 => Ok(Self::L59(boxed_gfdn::<59>())),
            60 => Ok(Self::L60(boxed_gfdn::<60>())),
            61 => Ok(Self::L61(boxed_gfdn::<61>())),
            62 => Ok(Self::L62(boxed_gfdn::<62>())),
            63 => Ok(Self::L63(boxed_gfdn::<63>())),
            64 => Ok(Self::L64(boxed_gfdn::<64>())),
            _ => Err(RoomError::InvalidDelayConfig),
        }
    }

    /// Delay-line count of the active engine.
    pub fn line_count(&self) -> usize {
        match self {
            Self::L4(_) => 4,
            Self::L5(_) => 5,
            Self::L6(_) => 6,
            Self::L7(_) => 7,
            Self::L8(_) => 8,
            Self::L9(_) => 9,
            Self::L10(_) => 10,
            Self::L11(_) => 11,
            Self::L12(_) => 12,
            Self::L13(_) => 13,
            Self::L14(_) => 14,
            Self::L15(_) => 15,
            Self::L16(_) => 16,
            Self::L17(_) => 17,
            Self::L18(_) => 18,
            Self::L19(_) => 19,
            Self::L20(_) => 20,
            Self::L21(_) => 21,
            Self::L22(_) => 22,
            Self::L23(_) => 23,
            Self::L24(_) => 24,
            Self::L25(_) => 25,
            Self::L26(_) => 26,
            Self::L27(_) => 27,
            Self::L28(_) => 28,
            Self::L29(_) => 29,
            Self::L30(_) => 30,
            Self::L31(_) => 31,
            Self::L32(_) => 32,
            Self::L33(_) => 33,
            Self::L34(_) => 34,
            Self::L35(_) => 35,
            Self::L36(_) => 36,
            Self::L37(_) => 37,
            Self::L38(_) => 38,
            Self::L39(_) => 39,
            Self::L40(_) => 40,
            Self::L41(_) => 41,
            Self::L42(_) => 42,
            Self::L43(_) => 43,
            Self::L44(_) => 44,
            Self::L45(_) => 45,
            Self::L46(_) => 46,
            Self::L47(_) => 47,
            Self::L48(_) => 48,
            Self::L49(_) => 49,
            Self::L50(_) => 50,
            Self::L51(_) => 51,
            Self::L52(_) => 52,
            Self::L53(_) => 53,
            Self::L54(_) => 54,
            Self::L55(_) => 55,
            Self::L56(_) => 56,
            Self::L57(_) => 57,
            Self::L58(_) => 58,
            Self::L59(_) => 59,
            Self::L60(_) => 60,
            Self::L61(_) => 61,
            Self::L62(_) => 62,
            Self::L63(_) => 63,
            Self::L64(_) => 64,
        }
    }

    /// Set the Ambisonics output order used when projecting diffuse lines into HOA.
    pub fn set_hoa_order(&mut self, order: HoaOrder) {
        match self {
            Self::L4(g) => g.set_hoa_order(order),
            Self::L5(g) => g.set_hoa_order(order),
            Self::L6(g) => g.set_hoa_order(order),
            Self::L7(g) => g.set_hoa_order(order),
            Self::L8(g) => g.set_hoa_order(order),
            Self::L9(g) => g.set_hoa_order(order),
            Self::L10(g) => g.set_hoa_order(order),
            Self::L11(g) => g.set_hoa_order(order),
            Self::L12(g) => g.set_hoa_order(order),
            Self::L13(g) => g.set_hoa_order(order),
            Self::L14(g) => g.set_hoa_order(order),
            Self::L15(g) => g.set_hoa_order(order),
            Self::L16(g) => g.set_hoa_order(order),
            Self::L17(g) => g.set_hoa_order(order),
            Self::L18(g) => g.set_hoa_order(order),
            Self::L19(g) => g.set_hoa_order(order),
            Self::L20(g) => g.set_hoa_order(order),
            Self::L21(g) => g.set_hoa_order(order),
            Self::L22(g) => g.set_hoa_order(order),
            Self::L23(g) => g.set_hoa_order(order),
            Self::L24(g) => g.set_hoa_order(order),
            Self::L25(g) => g.set_hoa_order(order),
            Self::L26(g) => g.set_hoa_order(order),
            Self::L27(g) => g.set_hoa_order(order),
            Self::L28(g) => g.set_hoa_order(order),
            Self::L29(g) => g.set_hoa_order(order),
            Self::L30(g) => g.set_hoa_order(order),
            Self::L31(g) => g.set_hoa_order(order),
            Self::L32(g) => g.set_hoa_order(order),
            Self::L33(g) => g.set_hoa_order(order),
            Self::L34(g) => g.set_hoa_order(order),
            Self::L35(g) => g.set_hoa_order(order),
            Self::L36(g) => g.set_hoa_order(order),
            Self::L37(g) => g.set_hoa_order(order),
            Self::L38(g) => g.set_hoa_order(order),
            Self::L39(g) => g.set_hoa_order(order),
            Self::L40(g) => g.set_hoa_order(order),
            Self::L41(g) => g.set_hoa_order(order),
            Self::L42(g) => g.set_hoa_order(order),
            Self::L43(g) => g.set_hoa_order(order),
            Self::L44(g) => g.set_hoa_order(order),
            Self::L45(g) => g.set_hoa_order(order),
            Self::L46(g) => g.set_hoa_order(order),
            Self::L47(g) => g.set_hoa_order(order),
            Self::L48(g) => g.set_hoa_order(order),
            Self::L49(g) => g.set_hoa_order(order),
            Self::L50(g) => g.set_hoa_order(order),
            Self::L51(g) => g.set_hoa_order(order),
            Self::L52(g) => g.set_hoa_order(order),
            Self::L53(g) => g.set_hoa_order(order),
            Self::L54(g) => g.set_hoa_order(order),
            Self::L55(g) => g.set_hoa_order(order),
            Self::L56(g) => g.set_hoa_order(order),
            Self::L57(g) => g.set_hoa_order(order),
            Self::L58(g) => g.set_hoa_order(order),
            Self::L59(g) => g.set_hoa_order(order),
            Self::L60(g) => g.set_hoa_order(order),
            Self::L61(g) => g.set_hoa_order(order),
            Self::L62(g) => g.set_hoa_order(order),
            Self::L63(g) => g.set_hoa_order(order),
            Self::L64(g) => g.set_hoa_order(order),
        }
    }

    /// Configure delay lines, group topology, and feedback matrix outside the audio thread.
    pub fn configure(
        &mut self,
        sample_rate_hz: f32,
        delays: &[usize],
        matrix: MatrixKind,
    ) -> Result<(), RoomError> {
        match self {
            Self::L4(g) => {
                if delays.len() != 4 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 4];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L5(g) => {
                if delays.len() != 5 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 5];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L6(g) => {
                if delays.len() != 6 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 6];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L7(g) => {
                if delays.len() != 7 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 7];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L8(g) => {
                if delays.len() != 8 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 8];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L9(g) => {
                if delays.len() != 9 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 9];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L10(g) => {
                if delays.len() != 10 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 10];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L11(g) => {
                if delays.len() != 11 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 11];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L12(g) => {
                if delays.len() != 12 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 12];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L13(g) => {
                if delays.len() != 13 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 13];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L14(g) => {
                if delays.len() != 14 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 14];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L15(g) => {
                if delays.len() != 15 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 15];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L16(g) => {
                if delays.len() != 16 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 16];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L17(g) => {
                if delays.len() != 17 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 17];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L18(g) => {
                if delays.len() != 18 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 18];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L19(g) => {
                if delays.len() != 19 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 19];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L20(g) => {
                if delays.len() != 20 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 20];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L21(g) => {
                if delays.len() != 21 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 21];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L22(g) => {
                if delays.len() != 22 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 22];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L23(g) => {
                if delays.len() != 23 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 23];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L24(g) => {
                if delays.len() != 24 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 24];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L25(g) => {
                if delays.len() != 25 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 25];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L26(g) => {
                if delays.len() != 26 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 26];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L27(g) => {
                if delays.len() != 27 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 27];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L28(g) => {
                if delays.len() != 28 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 28];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L29(g) => {
                if delays.len() != 29 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 29];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L30(g) => {
                if delays.len() != 30 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 30];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L31(g) => {
                if delays.len() != 31 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 31];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L32(g) => {
                if delays.len() != 32 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 32];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L33(g) => {
                if delays.len() != 33 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 33];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L34(g) => {
                if delays.len() != 34 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 34];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L35(g) => {
                if delays.len() != 35 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 35];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L36(g) => {
                if delays.len() != 36 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 36];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L37(g) => {
                if delays.len() != 37 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 37];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L38(g) => {
                if delays.len() != 38 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 38];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L39(g) => {
                if delays.len() != 39 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 39];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L40(g) => {
                if delays.len() != 40 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 40];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L41(g) => {
                if delays.len() != 41 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 41];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L42(g) => {
                if delays.len() != 42 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 42];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L43(g) => {
                if delays.len() != 43 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 43];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L44(g) => {
                if delays.len() != 44 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 44];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L45(g) => {
                if delays.len() != 45 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 45];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L46(g) => {
                if delays.len() != 46 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 46];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L47(g) => {
                if delays.len() != 47 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 47];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L48(g) => {
                if delays.len() != 48 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 48];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L49(g) => {
                if delays.len() != 49 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 49];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L50(g) => {
                if delays.len() != 50 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 50];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L51(g) => {
                if delays.len() != 51 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 51];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L52(g) => {
                if delays.len() != 52 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 52];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L53(g) => {
                if delays.len() != 53 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 53];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L54(g) => {
                if delays.len() != 54 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 54];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L55(g) => {
                if delays.len() != 55 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 55];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L56(g) => {
                if delays.len() != 56 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 56];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L57(g) => {
                if delays.len() != 57 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 57];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L58(g) => {
                if delays.len() != 58 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 58];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L59(g) => {
                if delays.len() != 59 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 59];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L60(g) => {
                if delays.len() != 60 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 60];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L61(g) => {
                if delays.len() != 61 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 61];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L62(g) => {
                if delays.len() != 62 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 62];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L63(g) => {
                if delays.len() != 63 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 63];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
            Self::L64(g) => {
                if delays.len() != 64 {
                    return Err(RoomError::InvalidDelayConfig);
                }
                let mut d = [0usize; 64];
                d.copy_from_slice(delays);
                g.configure(sample_rate_hz, &d, matrix)
            }
        }
    }

    /// Update live acoustic scene targets.
    pub fn set_params(&mut self, params: &ReverbSceneParams) {
        match self {
            Self::L4(g) => g.set_params(params),
            Self::L5(g) => g.set_params(params),
            Self::L6(g) => g.set_params(params),
            Self::L7(g) => g.set_params(params),
            Self::L8(g) => g.set_params(params),
            Self::L9(g) => g.set_params(params),
            Self::L10(g) => g.set_params(params),
            Self::L11(g) => g.set_params(params),
            Self::L12(g) => g.set_params(params),
            Self::L13(g) => g.set_params(params),
            Self::L14(g) => g.set_params(params),
            Self::L15(g) => g.set_params(params),
            Self::L16(g) => g.set_params(params),
            Self::L17(g) => g.set_params(params),
            Self::L18(g) => g.set_params(params),
            Self::L19(g) => g.set_params(params),
            Self::L20(g) => g.set_params(params),
            Self::L21(g) => g.set_params(params),
            Self::L22(g) => g.set_params(params),
            Self::L23(g) => g.set_params(params),
            Self::L24(g) => g.set_params(params),
            Self::L25(g) => g.set_params(params),
            Self::L26(g) => g.set_params(params),
            Self::L27(g) => g.set_params(params),
            Self::L28(g) => g.set_params(params),
            Self::L29(g) => g.set_params(params),
            Self::L30(g) => g.set_params(params),
            Self::L31(g) => g.set_params(params),
            Self::L32(g) => g.set_params(params),
            Self::L33(g) => g.set_params(params),
            Self::L34(g) => g.set_params(params),
            Self::L35(g) => g.set_params(params),
            Self::L36(g) => g.set_params(params),
            Self::L37(g) => g.set_params(params),
            Self::L38(g) => g.set_params(params),
            Self::L39(g) => g.set_params(params),
            Self::L40(g) => g.set_params(params),
            Self::L41(g) => g.set_params(params),
            Self::L42(g) => g.set_params(params),
            Self::L43(g) => g.set_params(params),
            Self::L44(g) => g.set_params(params),
            Self::L45(g) => g.set_params(params),
            Self::L46(g) => g.set_params(params),
            Self::L47(g) => g.set_params(params),
            Self::L48(g) => g.set_params(params),
            Self::L49(g) => g.set_params(params),
            Self::L50(g) => g.set_params(params),
            Self::L51(g) => g.set_params(params),
            Self::L52(g) => g.set_params(params),
            Self::L53(g) => g.set_params(params),
            Self::L54(g) => g.set_params(params),
            Self::L55(g) => g.set_params(params),
            Self::L56(g) => g.set_params(params),
            Self::L57(g) => g.set_params(params),
            Self::L58(g) => g.set_params(params),
            Self::L59(g) => g.set_params(params),
            Self::L60(g) => g.set_params(params),
            Self::L61(g) => g.set_params(params),
            Self::L62(g) => g.set_params(params),
            Self::L63(g) => g.set_params(params),
            Self::L64(g) => g.set_params(params),
        }
    }

    /// Snap smoothed gains immediately to the current targets.
    pub fn snap_gains(&mut self) {
        match self {
            Self::L4(g) => g.snap_gains(),
            Self::L5(g) => g.snap_gains(),
            Self::L6(g) => g.snap_gains(),
            Self::L7(g) => g.snap_gains(),
            Self::L8(g) => g.snap_gains(),
            Self::L9(g) => g.snap_gains(),
            Self::L10(g) => g.snap_gains(),
            Self::L11(g) => g.snap_gains(),
            Self::L12(g) => g.snap_gains(),
            Self::L13(g) => g.snap_gains(),
            Self::L14(g) => g.snap_gains(),
            Self::L15(g) => g.snap_gains(),
            Self::L16(g) => g.snap_gains(),
            Self::L17(g) => g.snap_gains(),
            Self::L18(g) => g.snap_gains(),
            Self::L19(g) => g.snap_gains(),
            Self::L20(g) => g.snap_gains(),
            Self::L21(g) => g.snap_gains(),
            Self::L22(g) => g.snap_gains(),
            Self::L23(g) => g.snap_gains(),
            Self::L24(g) => g.snap_gains(),
            Self::L25(g) => g.snap_gains(),
            Self::L26(g) => g.snap_gains(),
            Self::L27(g) => g.snap_gains(),
            Self::L28(g) => g.snap_gains(),
            Self::L29(g) => g.snap_gains(),
            Self::L30(g) => g.snap_gains(),
            Self::L31(g) => g.snap_gains(),
            Self::L32(g) => g.snap_gains(),
            Self::L33(g) => g.snap_gains(),
            Self::L34(g) => g.snap_gains(),
            Self::L35(g) => g.snap_gains(),
            Self::L36(g) => g.snap_gains(),
            Self::L37(g) => g.snap_gains(),
            Self::L38(g) => g.snap_gains(),
            Self::L39(g) => g.snap_gains(),
            Self::L40(g) => g.snap_gains(),
            Self::L41(g) => g.snap_gains(),
            Self::L42(g) => g.snap_gains(),
            Self::L43(g) => g.snap_gains(),
            Self::L44(g) => g.snap_gains(),
            Self::L45(g) => g.snap_gains(),
            Self::L46(g) => g.snap_gains(),
            Self::L47(g) => g.snap_gains(),
            Self::L48(g) => g.snap_gains(),
            Self::L49(g) => g.snap_gains(),
            Self::L50(g) => g.snap_gains(),
            Self::L51(g) => g.snap_gains(),
            Self::L52(g) => g.snap_gains(),
            Self::L53(g) => g.snap_gains(),
            Self::L54(g) => g.snap_gains(),
            Self::L55(g) => g.snap_gains(),
            Self::L56(g) => g.snap_gains(),
            Self::L57(g) => g.snap_gains(),
            Self::L58(g) => g.snap_gains(),
            Self::L59(g) => g.snap_gains(),
            Self::L60(g) => g.snap_gains(),
            Self::L61(g) => g.snap_gains(),
            Self::L62(g) => g.snap_gains(),
            Self::L63(g) => g.snap_gains(),
            Self::L64(g) => g.snap_gains(),
        }
    }

    /// Process one mono send sample into the shared HOA bus.
    #[inline]
    pub fn process_into_hoa<const CH: usize>(&mut self, send_mono: f32, hoa: &mut [f32; CH]) {
        self.process_block(
            core::slice::from_ref(&send_mono),
            core::slice::from_mut(hoa),
        );
    }

    /// Dispatch the configured line count once per block.
    pub fn process_block<const CH: usize>(&mut self, send: &[f32], hoa: &mut [[f32; CH]]) {
        match self {
            Self::L4(g) => g.process_block(send, hoa),
            Self::L5(g) => g.process_block(send, hoa),
            Self::L6(g) => g.process_block(send, hoa),
            Self::L7(g) => g.process_block(send, hoa),
            Self::L8(g) => g.process_block(send, hoa),
            Self::L9(g) => g.process_block(send, hoa),
            Self::L10(g) => g.process_block(send, hoa),
            Self::L11(g) => g.process_block(send, hoa),
            Self::L12(g) => g.process_block(send, hoa),
            Self::L13(g) => g.process_block(send, hoa),
            Self::L14(g) => g.process_block(send, hoa),
            Self::L15(g) => g.process_block(send, hoa),
            Self::L16(g) => g.process_block(send, hoa),
            Self::L17(g) => g.process_block(send, hoa),
            Self::L18(g) => g.process_block(send, hoa),
            Self::L19(g) => g.process_block(send, hoa),
            Self::L20(g) => g.process_block(send, hoa),
            Self::L21(g) => g.process_block(send, hoa),
            Self::L22(g) => g.process_block(send, hoa),
            Self::L23(g) => g.process_block(send, hoa),
            Self::L24(g) => g.process_block(send, hoa),
            Self::L25(g) => g.process_block(send, hoa),
            Self::L26(g) => g.process_block(send, hoa),
            Self::L27(g) => g.process_block(send, hoa),
            Self::L28(g) => g.process_block(send, hoa),
            Self::L29(g) => g.process_block(send, hoa),
            Self::L30(g) => g.process_block(send, hoa),
            Self::L31(g) => g.process_block(send, hoa),
            Self::L32(g) => g.process_block(send, hoa),
            Self::L33(g) => g.process_block(send, hoa),
            Self::L34(g) => g.process_block(send, hoa),
            Self::L35(g) => g.process_block(send, hoa),
            Self::L36(g) => g.process_block(send, hoa),
            Self::L37(g) => g.process_block(send, hoa),
            Self::L38(g) => g.process_block(send, hoa),
            Self::L39(g) => g.process_block(send, hoa),
            Self::L40(g) => g.process_block(send, hoa),
            Self::L41(g) => g.process_block(send, hoa),
            Self::L42(g) => g.process_block(send, hoa),
            Self::L43(g) => g.process_block(send, hoa),
            Self::L44(g) => g.process_block(send, hoa),
            Self::L45(g) => g.process_block(send, hoa),
            Self::L46(g) => g.process_block(send, hoa),
            Self::L47(g) => g.process_block(send, hoa),
            Self::L48(g) => g.process_block(send, hoa),
            Self::L49(g) => g.process_block(send, hoa),
            Self::L50(g) => g.process_block(send, hoa),
            Self::L51(g) => g.process_block(send, hoa),
            Self::L52(g) => g.process_block(send, hoa),
            Self::L53(g) => g.process_block(send, hoa),
            Self::L54(g) => g.process_block(send, hoa),
            Self::L55(g) => g.process_block(send, hoa),
            Self::L56(g) => g.process_block(send, hoa),
            Self::L57(g) => g.process_block(send, hoa),
            Self::L58(g) => g.process_block(send, hoa),
            Self::L59(g) => g.process_block(send, hoa),
            Self::L60(g) => g.process_block(send, hoa),
            Self::L61(g) => g.process_block(send, hoa),
            Self::L62(g) => g.process_block(send, hoa),
            Self::L63(g) => g.process_block(send, hoa),
            Self::L64(g) => g.process_block(send, hoa),
        }
    }

    /// Stream binaural output with bounded stack scratch, including into
    /// bindings whose destination buffers have not yet been initialized.
    pub fn process_stereo_block<const CH: usize, const TAPS: usize>(
        &mut self,
        decoder: &mut HoaDecoder<CH, TAPS>,
        send: &[f32],
        mut write: impl FnMut(usize, f32, f32),
    ) {
        const FRAMES: usize = 64;
        for (index, chunk) in send.chunks(FRAMES).enumerate() {
            let mut hoa = [[0.0; CH]; FRAMES];
            self.process_block(chunk, &mut hoa);
            for (i, frame) in hoa[..chunk.len()].iter().enumerate() {
                let (l, r) = decoder.decode_binaural(frame);
                write(index * FRAMES + i, l, r);
            }
        }
    }

    /// Return the active feedback-matrix topology.
    pub fn matrix_kind(&self) -> MatrixKind {
        match self {
            Self::L4(g) => g.matrix_kind(),
            Self::L5(g) => g.matrix_kind(),
            Self::L6(g) => g.matrix_kind(),
            Self::L7(g) => g.matrix_kind(),
            Self::L8(g) => g.matrix_kind(),
            Self::L9(g) => g.matrix_kind(),
            Self::L10(g) => g.matrix_kind(),
            Self::L11(g) => g.matrix_kind(),
            Self::L12(g) => g.matrix_kind(),
            Self::L13(g) => g.matrix_kind(),
            Self::L14(g) => g.matrix_kind(),
            Self::L15(g) => g.matrix_kind(),
            Self::L16(g) => g.matrix_kind(),
            Self::L17(g) => g.matrix_kind(),
            Self::L18(g) => g.matrix_kind(),
            Self::L19(g) => g.matrix_kind(),
            Self::L20(g) => g.matrix_kind(),
            Self::L21(g) => g.matrix_kind(),
            Self::L22(g) => g.matrix_kind(),
            Self::L23(g) => g.matrix_kind(),
            Self::L24(g) => g.matrix_kind(),
            Self::L25(g) => g.matrix_kind(),
            Self::L26(g) => g.matrix_kind(),
            Self::L27(g) => g.matrix_kind(),
            Self::L28(g) => g.matrix_kind(),
            Self::L29(g) => g.matrix_kind(),
            Self::L30(g) => g.matrix_kind(),
            Self::L31(g) => g.matrix_kind(),
            Self::L32(g) => g.matrix_kind(),
            Self::L33(g) => g.matrix_kind(),
            Self::L34(g) => g.matrix_kind(),
            Self::L35(g) => g.matrix_kind(),
            Self::L36(g) => g.matrix_kind(),
            Self::L37(g) => g.matrix_kind(),
            Self::L38(g) => g.matrix_kind(),
            Self::L39(g) => g.matrix_kind(),
            Self::L40(g) => g.matrix_kind(),
            Self::L41(g) => g.matrix_kind(),
            Self::L42(g) => g.matrix_kind(),
            Self::L43(g) => g.matrix_kind(),
            Self::L44(g) => g.matrix_kind(),
            Self::L45(g) => g.matrix_kind(),
            Self::L46(g) => g.matrix_kind(),
            Self::L47(g) => g.matrix_kind(),
            Self::L48(g) => g.matrix_kind(),
            Self::L49(g) => g.matrix_kind(),
            Self::L50(g) => g.matrix_kind(),
            Self::L51(g) => g.matrix_kind(),
            Self::L52(g) => g.matrix_kind(),
            Self::L53(g) => g.matrix_kind(),
            Self::L54(g) => g.matrix_kind(),
            Self::L55(g) => g.matrix_kind(),
            Self::L56(g) => g.matrix_kind(),
            Self::L57(g) => g.matrix_kind(),
            Self::L58(g) => g.matrix_kind(),
            Self::L59(g) => g.matrix_kind(),
            Self::L60(g) => g.matrix_kind(),
            Self::L61(g) => g.matrix_kind(),
            Self::L62(g) => g.matrix_kind(),
            Self::L63(g) => g.matrix_kind(),
            Self::L64(g) => g.matrix_kind(),
        }
    }
}

/// Line count encoded by a preset, or `12` when the preset has no GFDN section.
pub fn preset_line_count(preset: &RoomPreset) -> usize {
    preset
        .gfdn
        .as_ref()
        .map(|g| g.delays_samples.len())
        .unwrap_or(12)
}

/// Apply a decoded `SRD1` preset, switching the engine width to the preset line count.
///
/// Live `gfdn` and `decoder` stay unchanged when validation or configuration fails.
pub fn apply_runtime_preset<const CH: usize, const MAX_TAPS: usize>(
    gfdn: &mut RuntimeGfdn,
    decoder: &mut Box<HoaDecoder<CH, MAX_TAPS>>,
    preset: &RoomPreset,
    sample_rate_hz: f32,
) -> Result<(), RoomError> {
    match preset_line_count(preset) {
        4 => apply_n::<4, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        5 => apply_n::<5, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        6 => apply_n::<6, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        7 => apply_n::<7, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        8 => apply_n::<8, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        9 => apply_n::<9, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        10 => apply_n::<10, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        11 => apply_n::<11, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        12 => apply_n::<12, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        13 => apply_n::<13, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        14 => apply_n::<14, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        15 => apply_n::<15, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        16 => apply_n::<16, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        17 => apply_n::<17, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        18 => apply_n::<18, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        19 => apply_n::<19, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        20 => apply_n::<20, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        21 => apply_n::<21, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        22 => apply_n::<22, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        23 => apply_n::<23, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        24 => apply_n::<24, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        25 => apply_n::<25, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        26 => apply_n::<26, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        27 => apply_n::<27, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        28 => apply_n::<28, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        29 => apply_n::<29, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        30 => apply_n::<30, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        31 => apply_n::<31, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        32 => apply_n::<32, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        33 => apply_n::<33, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        34 => apply_n::<34, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        35 => apply_n::<35, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        36 => apply_n::<36, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        37 => apply_n::<37, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        38 => apply_n::<38, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        39 => apply_n::<39, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        40 => apply_n::<40, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        41 => apply_n::<41, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        42 => apply_n::<42, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        43 => apply_n::<43, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        44 => apply_n::<44, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        45 => apply_n::<45, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        46 => apply_n::<46, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        47 => apply_n::<47, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        48 => apply_n::<48, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        49 => apply_n::<49, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        50 => apply_n::<50, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        51 => apply_n::<51, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        52 => apply_n::<52, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        53 => apply_n::<53, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        54 => apply_n::<54, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        55 => apply_n::<55, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        56 => apply_n::<56, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        57 => apply_n::<57, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        58 => apply_n::<58, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        59 => apply_n::<59, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        60 => apply_n::<60, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        61 => apply_n::<61, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        62 => apply_n::<62, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        63 => apply_n::<63, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        64 => apply_n::<64, CH, MAX_TAPS>(gfdn, decoder, preset, sample_rate_hz),
        _ => Err(RoomError::InvalidDelayConfig),
    }
}
