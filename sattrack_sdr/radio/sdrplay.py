"""SDRplay API 3.x through ctypes: device list and IQ streaming from an RSP1B.

The structures mirror the C headers of API 3.15 (C:\\Program Files\\SDRplay\\API\\inc).
Only the fields at the start of each structure are actually used, but every
structure is declared in full so that the offsets match the DLL.

The SDRplay API service (sdrplay_apiService.exe) must be running; it is installed
and started together with the API.
"""

from __future__ import annotations

import ctypes as C
import logging
import os
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from sattrack_sdr import dsp
from sattrack_sdr.radio.base import RadioError

log = logging.getLogger(__name__)

# --- constants ---------------------------------------------------------------
MAX_DEVICES = 16
HW_NAMES = {1: "RSP1", 255: "RSP1A", 2: "RSP2", 3: "RSPduo", 4: "RSPdx", 6: "RSP1B", 7: "RSPdx-R2"}
RSP1B_ID = 6

TUNER_A = 1
UPDATE_TUNER_GR = 0x00008000
UPDATE_TUNER_FRF = 0x00020000
UPDATE_CTRL_AGC = 0x01000000
UPDATE_CTRL_OVERLOAD_ACK = 0x04000000
UPDATE_EXT1_NONE = 0

BW_0_200 = 200
IF_ZERO = 0
LO_AUTO = 1
AGC_DISABLE = 0
AGC_50HZ = 2
ISOCH = 0

EVENT_GAIN_CHANGE = 0
EVENT_POWER_OVERLOAD = 1
EVENT_DEVICE_REMOVED = 2
EVENT_DEVICE_FAILURE = 4
OVERLOAD_DETECTED = 0

DEFAULT_DLL = Path(r"C:\Program Files\SDRplay\API\x64\sdrplay_api.dll")

enum = C.c_int
uchar = C.c_ubyte


# --- structures (sdrplay_api_*.h) -------------------------------------------
class DeviceT(C.Structure):
    _fields_ = [("SerNo", C.c_char * 64), ("hwVer", uchar), ("tuner", enum), ("rspDuoMode", enum),
                ("valid", uchar), ("rspDuoSampleFreq", C.c_double), ("dev", C.c_void_p)]


class FsFreqT(C.Structure):
    _fields_ = [("fsHz", C.c_double), ("syncUpdate", uchar), ("reCal", uchar)]


class SyncUpdateT(C.Structure):
    _fields_ = [("sampleNum", C.c_uint), ("period", C.c_uint)]


class ResetFlagsT(C.Structure):
    _fields_ = [("resetGainUpdate", uchar), ("resetRfUpdate", uchar), ("resetFsUpdate", uchar)]


class Rsp1aParamsT(C.Structure):
    _fields_ = [("rfNotchEnable", uchar), ("rfDabNotchEnable", uchar)]


class Rsp2ParamsT(C.Structure):
    _fields_ = [("extRefOutputEn", uchar)]


class RspDuoParamsT(C.Structure):
    _fields_ = [("extRefOutputEn", C.c_int)]


class RspDxParamsT(C.Structure):
    _fields_ = [("hdrEnable", uchar), ("biasTEnable", uchar), ("antennaSel", enum),
                ("rfNotchEnable", uchar), ("rfDabNotchEnable", uchar)]


class DevParamsT(C.Structure):
    _fields_ = [("ppm", C.c_double), ("fsFreq", FsFreqT), ("syncUpdate", SyncUpdateT),
                ("resetFlags", ResetFlagsT), ("mode", enum), ("samplesPerPkt", C.c_uint),
                ("rsp1aParams", Rsp1aParamsT), ("rsp2Params", Rsp2ParamsT),
                ("rspDuoParams", RspDuoParamsT), ("rspDxParams", RspDxParamsT)]


class GainValuesT(C.Structure):
    _fields_ = [("curr", C.c_float), ("max", C.c_float), ("min", C.c_float)]


class GainT(C.Structure):
    _fields_ = [("gRdB", C.c_int), ("LNAstate", uchar), ("syncUpdate", uchar), ("minGr", enum),
                ("gainVals", GainValuesT)]


class RfFreqT(C.Structure):
    _fields_ = [("rfHz", C.c_double), ("syncUpdate", uchar)]


class DcOffsetTunerT(C.Structure):
    _fields_ = [("dcCal", uchar), ("speedUp", uchar), ("trackTime", C.c_int), ("refreshRateTime", C.c_int)]


class TunerParamsT(C.Structure):
    _fields_ = [("bwType", enum), ("ifType", enum), ("loMode", enum), ("gain", GainT),
                ("rfFreq", RfFreqT), ("dcOffsetTuner", DcOffsetTunerT)]


class DcOffsetT(C.Structure):
    _fields_ = [("DCenable", uchar), ("IQenable", uchar)]


class DecimationT(C.Structure):
    _fields_ = [("enable", uchar), ("decimationFactor", uchar), ("wideBandSignal", uchar)]


class AgcT(C.Structure):
    _fields_ = [("enable", enum), ("setPoint_dBfs", C.c_int), ("attack_ms", C.c_ushort),
                ("decay_ms", C.c_ushort), ("decay_delay_ms", C.c_ushort),
                ("decay_threshold_dB", C.c_ushort), ("syncUpdate", C.c_int)]


class ControlParamsT(C.Structure):
    _fields_ = [("dcOffset", DcOffsetT), ("decimation", DecimationT), ("agc", AgcT), ("adsbMode", enum)]


class Rsp1aTunerParamsT(C.Structure):
    _fields_ = [("biasTEnable", uchar)]


class Rsp2TunerParamsT(C.Structure):
    _fields_ = [("biasTEnable", uchar), ("amPortSel", enum), ("antennaSel", enum), ("rfNotchEnable", uchar)]


class RspDuoResetSlaveFlagsT(C.Structure):
    _fields_ = [("resetGainUpdate", uchar), ("resetRfUpdate", uchar)]


class RspDuoTunerParamsT(C.Structure):
    _fields_ = [("biasTEnable", uchar), ("tuner1AmPortSel", enum), ("tuner1AmNotchEnable", uchar),
                ("rfNotchEnable", uchar), ("rfDabNotchEnable", uchar),
                ("resetSlaveFlags", RspDuoResetSlaveFlagsT)]


class RspDxTunerParamsT(C.Structure):
    _fields_ = [("hdrBw", enum)]


class RxChannelParamsT(C.Structure):
    _fields_ = [("tunerParams", TunerParamsT), ("ctrlParams", ControlParamsT),
                ("rsp1aTunerParams", Rsp1aTunerParamsT), ("rsp2TunerParams", Rsp2TunerParamsT),
                ("rspDuoTunerParams", RspDuoTunerParamsT), ("rspDxTunerParams", RspDxTunerParamsT)]


class DeviceParamsT(C.Structure):
    _fields_ = [("devParams", C.POINTER(DevParamsT)), ("rxChannelA", C.POINTER(RxChannelParamsT)),
                ("rxChannelB", C.POINTER(RxChannelParamsT))]


class StreamCbParamsT(C.Structure):
    _fields_ = [("firstSampleNum", C.c_uint), ("grChanged", C.c_int), ("rfChanged", C.c_int),
                ("fsChanged", C.c_int), ("numSamples", C.c_uint)]


class GainCbParamT(C.Structure):
    _fields_ = [("gRdB", C.c_uint), ("lnaGRdB", C.c_uint), ("currGain", C.c_double)]


class EventParamsT(C.Union):
    _fields_ = [("gainParams", GainCbParamT), ("powerOverloadChangeType", enum), ("rspDuoModeChangeType", enum)]


StreamCallback = C.CFUNCTYPE(None, C.POINTER(C.c_short), C.POINTER(C.c_short), C.POINTER(StreamCbParamsT),
                             C.c_uint, C.c_uint, C.c_void_p)
EventCallback = C.CFUNCTYPE(None, enum, enum, C.POINTER(EventParamsT), C.c_void_p)


class CallbackFnsT(C.Structure):
    _fields_ = [("StreamACbFn", StreamCallback), ("StreamBCbFn", StreamCallback), ("EventCbFn", EventCallback)]


# --- library -----------------------------------------------------------------
class _Api:
    """The DLL, opened once per process (sdrplay_api_Open / Close)."""

    def __init__(self, dll_path: str | None):
        path = Path(dll_path) if dll_path else DEFAULT_DLL
        if not path.exists():
            raise RadioError(f"Няма SDRplay API ({path}). Инсталирайте „SDRplay API 3.x“ от sdrplay.com.")
        os.add_dll_directory(str(path.parent))
        lib = C.CDLL(str(path))
        err = enum
        sig = {
            "sdrplay_api_Open": (err, []),
            "sdrplay_api_Close": (err, []),
            "sdrplay_api_ApiVersion": (err, [C.POINTER(C.c_float)]),
            "sdrplay_api_LockDeviceApi": (err, []),
            "sdrplay_api_UnlockDeviceApi": (err, []),
            "sdrplay_api_GetDevices": (err, [C.POINTER(DeviceT), C.POINTER(C.c_uint), C.c_uint]),
            "sdrplay_api_SelectDevice": (err, [C.POINTER(DeviceT)]),
            "sdrplay_api_ReleaseDevice": (err, [C.POINTER(DeviceT)]),
            "sdrplay_api_GetErrorString": (C.c_char_p, [err]),
            "sdrplay_api_GetDeviceParams": (err, [C.c_void_p, C.POINTER(C.POINTER(DeviceParamsT))]),
            "sdrplay_api_Init": (err, [C.c_void_p, C.POINTER(CallbackFnsT), C.c_void_p]),
            "sdrplay_api_Uninit": (err, [C.c_void_p]),
            "sdrplay_api_Update": (err, [C.c_void_p, enum, C.c_uint, C.c_uint]),
        }
        for name, (res, args) in sig.items():
            f = getattr(lib, name)
            f.restype, f.argtypes = res, args
        self.lib = lib
        self.path = path
        self.check(lib.sdrplay_api_Open(), "Open",
                   hint="Услугата „SDRplay API Service“ работи ли? (RestartService.bat в папката на API)")
        v = C.c_float()
        self.check(lib.sdrplay_api_ApiVersion(C.byref(v)), "ApiVersion")
        self.version = round(v.value, 2)

    def check(self, code: int, what: str, hint: str = "") -> None:
        if code != 0:
            msg = self.lib.sdrplay_api_GetErrorString(code)
            text = msg.decode(errors="replace") if msg else f"код {code}"
            raise RadioError(f"SDRplay {what}: {text}" + (f". {hint}" if hint else ""))


_api: _Api | None = None
_api_lock = threading.Lock()


def api(dll_path: str | None = None) -> _Api:
    global _api
    with _api_lock:
        if _api is None:
            _api = _Api(dll_path)
        return _api


def list_devices(dll_path: str | None = None) -> list[dict]:
    """Connected devices that are not taken by another program."""
    a = api(dll_path)
    devs = (DeviceT * MAX_DEVICES)()
    n = C.c_uint(0)
    a.check(a.lib.sdrplay_api_LockDeviceApi(), "LockDeviceApi")
    try:
        a.check(a.lib.sdrplay_api_GetDevices(devs, C.byref(n), MAX_DEVICES), "GetDevices")
    finally:
        a.lib.sdrplay_api_UnlockDeviceApi()
    return [{"serial": devs[i].SerNo.decode(errors="replace"), "hw": devs[i].hwVer,
             "model": HW_NAMES.get(devs[i].hwVer, f"hwVer {devs[i].hwVer}")} for i in range(n.value)]


class SdrplaySource:
    """Streams complex IQ at dsp.IQ_RATE from the selected RSP (tuner A)."""

    sample_rate = dsp.IQ_RATE

    def __init__(self, sdr_cfg: dict):
        self.cfg = sdr_cfg
        self.overloads = 0
        self.error: str | None = None
        self.gain_db: float | None = None
        self._dev: DeviceT | None = None
        self._params = None
        self._cbs = None
        self.description = ""

    def probe(self) -> str:
        a = api(self.cfg.get("api_dll"))
        devs = list_devices(self.cfg.get("api_dll"))
        if not devs:
            raise RadioError("Няма свободен SDRplay приемник (USB кабел? Заето от SDRconnect/SDRuno?).")
        want = self.cfg.get("serial")
        txt = ", ".join(f"{d['model']} SN {d['serial']}" for d in devs)
        if want and not any(d["serial"] == want for d in devs):
            raise RadioError(f"Няма приемник със сериен номер {want}; намерени: {txt}")
        return f"{txt}  (API {a.version})"

    def start(self, center_hz: float, on_iq: Callable[[np.ndarray], None]) -> None:
        a = api(self.cfg.get("api_dll"))
        lib = a.lib
        devs = (DeviceT * MAX_DEVICES)()
        n = C.c_uint(0)
        a.check(lib.sdrplay_api_LockDeviceApi(), "LockDeviceApi")
        try:
            a.check(lib.sdrplay_api_GetDevices(devs, C.byref(n), MAX_DEVICES), "GetDevices")
            found = [devs[i] for i in range(n.value)]
            want = self.cfg.get("serial")
            if want:
                found = [d for d in found if d.SerNo.decode(errors="replace") == want]
            if not found:
                raise RadioError("Няма свободен SDRplay приемник"
                                 + (f" със сериен номер {want}" if want else "")
                                 + " (USB кабел? Заето от SDRconnect/SDRuno?).")
            found.sort(key=lambda d: d.hwVer != RSP1B_ID)          # RSP1B first
            dev = DeviceT.from_buffer_copy(found[0])
            if dev.hwVer != RSP1B_ID:
                log.warning("Приемникът е %s, не RSP1B — настройките са за RSP1B.",
                            HW_NAMES.get(dev.hwVer, dev.hwVer))
            a.check(lib.sdrplay_api_SelectDevice(C.byref(dev)), "SelectDevice")
        finally:
            lib.sdrplay_api_UnlockDeviceApi()
        self._dev = dev
        self.description = f"{HW_NAMES.get(dev.hwVer, dev.hwVer)} SN {dev.SerNo.decode(errors='replace')}"
        try:
            params = C.POINTER(DeviceParamsT)()
            a.check(lib.sdrplay_api_GetDeviceParams(dev.dev, C.byref(params)), "GetDeviceParams")
            self._params = params
            self._apply_params(center_hz)
            self._on_iq = on_iq
            self._cbs = CallbackFnsT(StreamCallback(self._stream_cb), StreamCallback(self._stream_cb),
                                     EventCallback(self._event_cb))
            a.check(lib.sdrplay_api_Init(dev.dev, C.byref(self._cbs), None), "Init")
        except Exception:
            lib.sdrplay_api_ReleaseDevice(C.byref(dev))
            self._dev = None
            raise
        log.info("SDR: %s, %.3f MHz LO, %d kS/s", self.description, center_hz / 1e6, self.sample_rate // 1000)

    def _apply_params(self, center_hz: float) -> None:
        c = self.cfg
        dp = self._params.contents.devParams.contents
        dp.ppm = float(c.get("ppm", 0.0))
        dp.fsFreq.fsHz = float(dsp.HW_SAMPLE_RATE)
        dp.mode = ISOCH
        dp.rsp1aParams.rfNotchEnable = int(bool(c.get("rf_notch")))
        dp.rsp1aParams.rfDabNotchEnable = int(bool(c.get("dab_notch")))
        ch = self._params.contents.rxChannelA.contents
        t = ch.tunerParams
        t.bwType, t.ifType, t.loMode = BW_0_200, IF_ZERO, LO_AUTO
        t.rfFreq.rfHz = float(center_hz)
        t.gain.LNAstate = int(c.get("lna_state", 2))
        t.gain.gRdB = int(c.get("if_gain_reduction_db", 40))
        ch.ctrlParams.decimation.enable = 1
        ch.ctrlParams.decimation.decimationFactor = dsp.HW_DECIMATION
        ch.ctrlParams.decimation.wideBandSignal = 0
        ch.ctrlParams.dcOffset.DCenable = 1
        ch.ctrlParams.dcOffset.IQenable = 1
        ch.ctrlParams.agc.enable = AGC_50HZ if c.get("agc", True) else AGC_DISABLE
        ch.ctrlParams.agc.setPoint_dBfs = int(c.get("agc_setpoint_dbfs", -30))
        ch.rsp1aTunerParams.biasTEnable = int(bool(c.get("bias_t")))

    # Callbacks run on the API's thread: they must never raise.
    def _stream_cb(self, xi, xq, params, n, reset, ctx) -> None:
        try:
            i = np.ctypeslib.as_array(xi, shape=(n,))
            q = np.ctypeslib.as_array(xq, shape=(n,))
            iq = np.empty(n, np.complex64)
            iq.real = i
            iq.imag = q
            iq *= 1 / 32768
            self._on_iq(iq)
        except Exception as e:  # pragma: no cover - hardware path
            self.error = f"поток: {e}"

    def _event_cb(self, event, tuner, params, ctx) -> None:
        try:
            if event == EVENT_POWER_OVERLOAD:
                if params.contents.powerOverloadChangeType == OVERLOAD_DETECTED:
                    self.overloads += 1
                api().lib.sdrplay_api_Update(self._dev.dev, tuner, UPDATE_CTRL_OVERLOAD_ACK, UPDATE_EXT1_NONE)
            elif event == EVENT_GAIN_CHANGE:
                self.gain_db = params.contents.gainParams.currGain
            elif event in (EVENT_DEVICE_REMOVED, EVENT_DEVICE_FAILURE):
                self.error = "приемникът е изключен от USB" if event == EVENT_DEVICE_REMOVED else "грешка в приемника"
        except Exception as e:  # pragma: no cover - hardware path
            self.error = f"събитие: {e}"

    def retune(self, center_hz: float) -> None:
        if self._dev is None:
            return
        self._params.contents.rxChannelA.contents.tunerParams.rfFreq.rfHz = float(center_hz)
        api().check(api().lib.sdrplay_api_Update(self._dev.dev, TUNER_A, UPDATE_TUNER_FRF, UPDATE_EXT1_NONE),
                    "Update(Frf)")

    def stop(self) -> None:
        if self._dev is None:
            return
        lib = api().lib
        try:
            lib.sdrplay_api_Uninit(self._dev.dev)
        finally:
            lib.sdrplay_api_ReleaseDevice(C.byref(self._dev))
            self._dev = None
            self._params = None
            log.info("SDR: приемникът е освободен")
