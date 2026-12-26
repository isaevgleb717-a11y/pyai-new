"""
pyai-new 0.6.0: Python-часть движка.

  * устройства CPU / GPU и бэкенды CUDA / OpenCL (PyAI(device=..., backend=...));
  * обучение: батчи, оптимизаторы, dropout, L2, ранняя остановка;
  * учёт использования и тарифы (Pricing, usage()), кэш predict, лимит значений на запрос;
  * блочное умножение матриц matmul и сравнение с NumPy (benchmark_matmul);
  * графики, экспорт в .npz, API-токены, HTTP-сервер (версии моделей, ограничение запросов, /usage).

Библиотека движка: pyai.dll (Windows) или libpyai.so (Linux). Если она не подходит, собирается из pyai.cpp.
"""

import argparse
import ast
import collections
import ctypes
import hashlib
import hmac
import json
import math
import operator
import os
import random
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

VERSION = "1.0.0"
# Версия интерфейса с pyai.cpp: должна совпадать с PYAI_ABI_VERSION в pyai.cpp
EXPECTED_ABI = 9


# ==========================================
# Ошибки
# ==========================================
class PyAIError(Exception):
    """Общая ошибка работы с pyai-new."""


class PyAIBackendError(PyAIError):
    """Не удалось загрузить движок, выбрать устройство или бэкенд."""


# ==========================================
# Константы
# ==========================================
ACT_CODES = {
    "linear": 0, "relu": 1, "sigmoid": 2, "tanh": 3, "softmax": 4,
    "leaky_relu": 5, "leakyrelu": 5, "gelu": 6,
}
ACT_NAMES = {0: "linear", 1: "relu", 2: "sigmoid", 3: "tanh", 4: "softmax", 5: "leaky_relu", 6: "gelu"}
LOSS_CODES = {"mse": 0, "cross_entropy": 1, "ce": 1}
LOSS_NAMES = {0: "mse", 1: "cross_entropy"}
OPT_CODES = {"sgd": 0, "momentum": 1, "adam": 2, "nesterov": 3, "adamw": 4, "amsgrad": 5}
OPT_NAMES = {0: "sgd", 1: "momentum", 2: "adam", 3: "nesterov", 4: "adamw", 5: "amsgrad"}
BACKEND_CODES = {"cpu": 0, "opencl": 1, "cuda": 2}
BACKEND_NAMES = {v: k for k, v in BACKEND_CODES.items()}
DEVICES = ("auto", "cpu", "gpu")
BACKENDS = ("auto", "cuda", "opencl")
QUANT_LEVELS = (32, 8, 4, 2)
MAGIC_V1 = b"pyai-new"
MAGIC_V2 = b"pyai-v2\x00"
OUT_BUF_SIZE = 512
MODEL_EXTENSIONS = (".houf", ".qwer", ".hoer", ".qwuf")
TOKEN_MAGIC = b"PYAITOK1"
TOKEN_HEX_LEN = 64
FOOTER_SIZE = len(TOKEN_MAGIC) + TOKEN_HEX_LEN
MAX_BODY_BYTES = 1024 * 1024
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
GPU_UNSUPPORTED_MSG = (
    "конфигурация не поддерживается на GPU: нужны loss='mse', optimizer='sgd', l2=0, "
    "без dropout и без softmax/leaky_relu/gelu. Используйте device='cpu'."
)
NO_COMPILER_MSG = (
    "Не найден компилятор C++ (g++, clang++ или cl), поэтому библиотеку нельзя собрать автоматически.\n"
    "Что делать: установите MinGW-w64 (даёт g++) или Visual Studio Build Tools с компонентом C++, "
    "либо положите готовый pyai.dll в папку pyai_new."
)

_HEX_RE = re.compile(r"^[0-9a-f]{%d}$" % TOKEN_HEX_LEN)
_AUTO_SUFFIX = re.compile(r"_\d+(?:\.\d+)?[KMBT]?_(?:F32|Q8|Q4|Q2)$")
_SAVE_ERRORS = {-1: "неверные параметры или сеть не найдена", -2: "слишком длинное имя файла",
                -3: "не удалось записать файл"}
_LOAD_ERRORS = {-1: "файл не является моделью или повреждён"}

_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_INT_P = ctypes.POINTER(ctypes.c_int)
_HERE = os.path.dirname(os.path.abspath(__file__))
LIBRARY_NAME = "pyai.dll" if os.name == "nt" else "libpyai.so"


class _NetConfig(ctypes.Structure):
    """Совпадает со структурой NetConfig в pyai.cpp."""
    _fields_ = [
        ("loss", ctypes.c_int32), ("optimizer", ctypes.c_int32),
        ("lr", ctypes.c_float), ("l2", ctypes.c_float), ("beta1", ctypes.c_float),
        ("beta2", ctypes.c_float), ("eps", ctypes.c_float), ("momentum", ctypes.c_float),
        ("seed", ctypes.c_uint32),
    ]


_NET_CFG_P = ctypes.POINTER(_NetConfig)


# ==========================================
# Загрузка библиотеки и сборка из pyai.cpp
# ==========================================
def _library_path():
    return os.path.join(_HERE, LIBRARY_NAME)


def _load_help(path, err):
    bits = "64" if sys.maxsize > 2 ** 32 else "32"
    return (
        f"Не удалось загрузить {os.path.basename(path)}: {err}\n"
        "Возможные причины:\n"
        f"  - библиотека не той разрядности: у вас {bits}-битный Python, а DLL нужна под него;\n"
        "  - не хватает системных библиотек: собирайте с -static (MinGW) или /MT (MSVC);\n"
        "  - файл повреждён или это не DLL.\n"
        "Что делать: соберите pyai.dll из pyai_new/pyai.cpp (команда в README) и положите её в папку pyai_new."
    )


def _abi_help(path, reason):
    return (
        f"{os.path.basename(path)} не подходит этой версии pyai-new: {reason}.\n"
        "Что делать: соберите pyai.dll заново из pyai_new/pyai.cpp этой же версии пакета (команда в README)."
    )


def _open_library(path):
    """Загружает библиотеку и проверяет версию интерфейса. При ошибке - PyAIBackendError с инструкцией."""
    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        raise PyAIBackendError(_load_help(path, e))
    fn = getattr(lib, "pyai_abi_version", None)
    if fn is None:
        raise PyAIBackendError(_abi_help(path, "в библиотеке нет pyai_abi_version (старая сборка)"))
    fn.argtypes = []
    fn.restype = ctypes.c_int
    version = fn()
    if version != EXPECTED_ABI:
        raise PyAIBackendError(_abi_help(path, f"версия библиотеки {version}, нужна {EXPECTED_ABI}"))
    return lib


def _default_cache_dir():
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "pyai_new", "build")


def _find_compiler():
    names = ["g++", "clang++", "cl"] if os.name == "nt" else ["g++", "clang++"]
    for name in names:
        path = shutil.which(name)
        if path:
            return name, path
    return None


def _compile_cmd(name, exe, src, out):
    if name == "cl":
        return [exe, "/nologo", "/std:c++17", "/O2", "/EHsc", "/MT", "/LD", src, "/Fe:" + out]
    cmd = [exe, "-std=c++17", "-O2", "-shared", src, "-o", out]
    if os.name == "nt":
        cmd += ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        cmd += ["-fPIC", "-ldl"]
    return cmd


def build_library(cache_dir=None):
    """Собирает библиотеку из pyai.cpp пакета и возвращает путь. Результат кэшируется."""
    src = os.path.join(_HERE, "pyai.cpp")
    if not os.path.exists(src):
        raise PyAIBackendError("В пакете нет pyai.cpp, поэтому библиотеку собрать нельзя. "
                               "Переустановите pyai-new или положите pyai.dll в папку pyai_new.")
    compiler = _find_compiler()
    if compiler is None:
        raise PyAIBackendError(NO_COMPILER_MSG)
    name, exe = compiler
    with open(src, "rb") as f:
        src_bytes = f.read()
    tag = hashlib.sha256(
        src_bytes + f"|{sys.platform}|{struct.calcsize('P') * 8}|{name}|{EXPECTED_ABI}".encode("utf-8")
    ).hexdigest()[:16]
    ext = ".dll" if os.name == "nt" else ".so"
    out_dir = cache_dir or _default_cache_dir()
    out = os.path.join(out_dir, f"pyai_{tag}{ext}")
    if os.path.exists(out):
        return out

    os.makedirs(out_dir, exist_ok=True)
    print(f"Собираю библиотеку из pyai.cpp ({name}), это один раз...", file=sys.stderr)
    work = tempfile.mkdtemp(prefix="pyai_build_")
    try:
        built = os.path.join(work, "pyai" + ext)
        proc = subprocess.run(_compile_cmd(name, exe, src, built), cwd=work,
                              capture_output=True, text=True, timeout=600)
        if proc.returncode != 0 or not os.path.exists(built):
            log = (proc.stdout + proc.stderr).strip()[-2000:]
            raise PyAIBackendError(f"Сборка pyai.cpp компилятором {name} не удалась:\n{log}")
        part = out + f".{os.getpid()}.part"
        shutil.copyfile(built, part)
        os.replace(part, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def _load_library(lib_path=None):
    """
    Возвращает (библиотека, путь). lib_path задан - берётся только он, без пересборки.
    Иначе - pyai.dll из пакета; если она не открывается или не той версии, собирается из pyai.cpp.
    """
    if lib_path is not None:
        if not os.path.exists(lib_path):
            raise PyAIBackendError(
                f"Не найдена библиотека движка: {lib_path}\n"
                f"Положите {LIBRARY_NAME} в папку pyai_new или соберите её из pyai_new/pyai.cpp (см. README)."
            )
        return _open_library(lib_path), lib_path
    packaged = _library_path()
    try:
        if not os.path.exists(packaged):
            raise PyAIBackendError(f"В пакете нет {LIBRARY_NAME}")
        return _open_library(packaged), packaged
    except PyAIBackendError as first:
        try:
            built = build_library()
        except PyAIBackendError as e:
            raise PyAIBackendError(f"{first}\n\nСобрать автоматически не получилось:\n{e}")
        return _open_library(built), built


_SHARED = {"lib": None}


def _shared_lib():
    """Библиотека для функций уровня модуля (matmul, gpu_name и т.п.), загружается один раз."""
    if _SHARED["lib"] is None:
        _SHARED["lib"], _ = _load_library()
    return _SHARED["lib"]


# ==========================================
# Бэкенды и устройства
# ==========================================
def _backend_list(lib):
    """Доступные бэкенды, например ['cuda', 'opencl']."""
    buf = ctypes.create_string_buffer(64)
    n = lib.pyai_available_backends(buf, len(buf))
    if n <= 0:
        return []
    return [x for x in buf.value.decode("ascii", "replace").split(",") if x]


def _backend_error(lib, name):
    code = BACKEND_CODES.get(name)
    if code is None:
        return ""
    buf = ctypes.create_string_buffer(2048)
    lib.pyai_backend_error(code, buf, len(buf))
    return buf.value.decode("utf-8", "replace")


def _resolve(lib, device, backend):
    """
    Возвращает (device, backend) для запроса. Явно запрошенный бэкенд никогда не подменяется молча.
    device='auto' и backend='auto' при отсутствии GPU дают CPU.
    """
    if device not in DEVICES:
        raise ValueError(f"device должен быть одним из {DEVICES}, получено {device!r}")
    if backend not in BACKENDS:
        raise ValueError(f"backend должен быть одним из {BACKENDS}, получено {backend!r}")
    if device == "cpu":
        return "cpu", "cpu"
    avail = _backend_list(lib)
    if backend == "auto":
        pick = next((b for b in ("cuda", "opencl") if b in avail), None)
    else:
        pick = backend if backend in avail else None
    if pick is None:
        if device == "auto" and backend == "auto":
            return "cpu", "cpu"
        names = ["cuda", "opencl"] if backend == "auto" else [backend]
        reasons = "; ".join(f"{n}: {_backend_error(lib, n) or 'недоступен'}" for n in names)
        raise PyAIBackendError(f"GPU-бэкенд недоступен ({reasons}). Используйте device='cpu'.")
    return "gpu", pick


def available_backends():
    """Список доступных GPU-бэкендов, например ['cuda', 'opencl'] или []."""
    try:
        return _backend_list(_shared_lib())
    except PyAIBackendError:
        return []


def available_devices():
    """Устройства: ['cpu'] или ['cpu', 'gpu']."""
    return ["cpu", "gpu"] if available_backends() else ["cpu"]


def gpu_name():
    """Название видеокарты, которую видит движок, или None."""
    try:
        lib = _shared_lib()
    except PyAIBackendError:
        return None
    lib.pyai_gpu_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.pyai_gpu_name.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(256)
    n = lib.pyai_gpu_name(buf, len(buf))
    return buf.value.decode("utf-8", "replace") if n >= 0 else None


# ==========================================
# API-токены моделей
# ==========================================
def new_token():
    return secrets.token_hex(TOKEN_HEX_LEN // 2)


def write_token(path, token=None):
    token = token or new_token()
    if not _HEX_RE.match(token):
        raise ValueError("Токен должен состоять из 64 hex-символов в нижнем регистре")
    with open(path, "ab") as f:
        f.write(TOKEN_MAGIC + token.encode("ascii"))
    return token


def read_token(path):
    if not os.path.exists(path):
        raise PyAIError(f"Файл не найден: {path}")
    if os.path.getsize(path) < FOOTER_SIZE:
        raise PyAIError(f"В файле {path} нет API-токена. Сохраните модель заново.")
    with open(path, "rb") as f:
        f.seek(-FOOTER_SIZE, os.SEEK_END)
        tail = f.read(FOOTER_SIZE)
    if tail[: len(TOKEN_MAGIC)] != TOKEN_MAGIC:
        raise PyAIError(f"В файле {path} нет API-токена. Сохраните модель заново.")
    token = tail[len(TOKEN_MAGIC):].decode("ascii")
    if not _HEX_RE.match(token):
        raise PyAIError(f"API-токен в файле {path} повреждён")
    return token


def apitoken(path):
    """API-токен модели (строка hex). Это строка, а не путь: open(apitoken(...)) не работает."""
    return read_token(path)


# ==========================================
# Заголовок модели, вспомогательные функции
# ==========================================
def _read_i32(f):
    return struct.unpack("<i", f.read(4))[0]


def _read_header(path):
    """Возвращает (quant_level, config_dict, [(size, activation, dropout), ...])."""
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic not in (MAGIC_V1, MAGIC_V2):
            raise PyAIError("Файл не является моделью pyai-new")
        ext_len = f.read(1)[0]
        f.read(ext_len)
        quant = _read_i32(f)
        if magic == MAGIC_V1:
            n = _read_i32(f)
            layers = [(s, a, 0.0) for s, a in (struct.unpack("<ii", f.read(8)) for _ in range(n))]
            config = {"loss": "mse", "optimizer": "sgd", "lr": 0.01, "l2": 0.0,
                      "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "momentum": 0.9, "seed": 0}
        else:
            loss, opt = struct.unpack("<ii", f.read(8))
            lr, l2, b1, b2, eps, mom = struct.unpack("<6f", f.read(24))
            seed = struct.unpack("<I", f.read(4))[0]
            n = _read_i32(f)
            layers = [struct.unpack("<iif", f.read(12)) for _ in range(n)]
            config = {"loss": LOSS_NAMES[loss], "optimizer": OPT_NAMES[opt], "lr": lr, "l2": l2,
                      "beta1": b1, "beta2": b2, "eps": eps, "momentum": mom, "seed": seed}
    return quant, config, layers


def _act_code(value):
    if isinstance(value, str):
        key = value.lower()
        if key not in ACT_CODES:
            raise ValueError(f"Неизвестная функция активации: {value!r}. Доступны: {sorted(set(ACT_CODES))}")
        return ACT_CODES[key]
    code = int(value)
    if code not in ACT_NAMES:
        raise ValueError(f"Неизвестный код активации: {code}")
    return code


def _dropouts(dropout, n):
    if isinstance(dropout, (int, float)):
        vals = [0.0] * n
        for l in range(1, n - 1):
            vals[l] = float(dropout)
    else:
        vals = [float(v) for v in dropout]
        if len(vals) != n:
            raise ValueError(f"Список dropout должен содержать {n} значений")
    for l, p in enumerate(vals):
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout должен быть в диапазоне [0, 1)")
        if p > 0 and l in (0, n - 1):
            raise ValueError("dropout допустим только на скрытых слоях")
    return vals


def _make_config(loss, optimizer, lr, l2, momentum, beta1, beta2, eps, seed):
    if loss not in LOSS_CODES:
        raise ValueError(f"loss должен быть 'mse' или 'cross_entropy', получено {loss!r}")
    if optimizer not in OPT_CODES:
        raise ValueError(f"optimizer должен быть 'sgd', 'momentum' или 'adam', получено {optimizer!r}")
    if not lr > 0:
        raise ValueError("lr должен быть больше нуля")
    if l2 < 0:
        raise ValueError("l2 не может быть отрицательным")
    if optimizer in ("momentum", "nesterov") and not 0 <= momentum < 1:
        raise ValueError("momentum должен быть в диапазоне [0, 1)")
    if optimizer in ("adam", "adamw", "amsgrad") and not (0 < beta1 < 1 and 0 < beta2 < 1 and eps > 0):
        raise ValueError("для adam/adamw/amsgrad нужны beta1, beta2 в (0, 1) и eps > 0")
    loss_key = "cross_entropy" if loss in ("cross_entropy", "ce") else "mse"
    seed = secrets.randbelow(2 ** 32) if seed is None else int(seed) & 0xFFFFFFFF
    cdict = {"loss": loss_key, "optimizer": optimizer, "lr": float(lr), "l2": float(l2),
             "beta1": float(beta1), "beta2": float(beta2), "eps": float(eps),
             "momentum": float(momentum), "seed": seed}
    cstruct = _NetConfig(loss=LOSS_CODES[loss_key], optimizer=OPT_CODES[optimizer], lr=float(lr),
                         l2=float(l2), beta1=float(beta1), beta2=float(beta2), eps=float(eps),
                         momentum=float(momentum), seed=seed)
    return cstruct, cdict


def _gpu_compatible(cdict, acts, drops):
    return (cdict["loss"] == "mse" and cdict["optimizer"] == "sgd" and cdict["l2"] == 0
            and all(a <= 3 for a in acts) and all(d == 0 for d in drops))


# ==========================================
# Тарифы и учёт
# ==========================================
class Pricing:
    """
    Тарифы задаёт пользователь, в условных единицах (например USD). По умолчанию всё бесплатно.

    input_per_million: цена за миллион входных значений (без попадания в кэш)
    cache_hit_per_million: цена за миллион входных значений, попавших в кэш
    output_per_million: цена за миллион выходных значений
    free_quota: бесплатная квота в тех же единицах; до неё всё бесплатно
    bill_training: тарифицировать ли обучение (fit) так же, как инференс
    max_values_per_request: лимит значений в одном запросе (predict_batch, evaluate, fit-батч).
                            None - без лимита
    """

    def __init__(self, input_per_million=0.0, cache_hit_per_million=0.0, output_per_million=0.0,
                 free_quota=0.0, bill_training=False, max_values_per_request=None):
        for name, v in (("input_per_million", input_per_million), ("cache_hit_per_million", cache_hit_per_million),
                        ("output_per_million", output_per_million), ("free_quota", free_quota)):
            if v < 0:
                raise ValueError(f"{name} не может быть отрицательным")
        if max_values_per_request is not None and max_values_per_request <= 0:
            raise ValueError("max_values_per_request должен быть больше нуля или None")
        self.input_per_million = float(input_per_million)
        self.cache_hit_per_million = float(cache_hit_per_million)
        self.output_per_million = float(output_per_million)
        self.free_quota = float(free_quota)
        self.bill_training = bool(bill_training)
        self.max_values_per_request = max_values_per_request


def _new_counters():
    return {"requests": 0, "input_values": 0, "cache_hit_values": 0, "output_values": 0,
            "train_input_values": 0, "train_output_values": 0, "last_context_percent": None}


# ==========================================
# Нейросеть
# ==========================================
class PyAI:
    """
    Нейросеть на движке pyai-new.

    device: 'auto' (GPU, если доступен, иначе CPU), 'cpu' или 'gpu'.
    backend: для GPU - 'auto' (CUDA, если есть, иначе OpenCL), 'cuda' или 'opencl'.
             Явно заданный недоступный бэкенд даёт ошибку, а не тихую подмену.
    pricing: Pricing или None (всё бесплатно).
    cache_size: сколько результатов predict хранить в кэше (0 - выключено).
    """

    def __init__(self, device="auto", backend="auto", lib_path=None, pricing=None, cache_size=1024):
        self.lib = None
        self.device = None
        self.backend = None
        self.net_id = -1
        self.input_size = 0
        self.output_size = 0
        self.layers = []
        self.dropouts = []
        self.config = {}
        self.token = None
        self.history = []
        self.val_history = []
        self.pricing = pricing or Pricing()
        self._cache = collections.OrderedDict()
        self._cache_size = max(0, int(cache_size))
        self._usage = _new_counters()
        self._requested = device
        self._requested_backend = backend

        self.lib, _ = _load_library(lib_path)
        self.device, self.backend = _resolve(self.lib, device, backend)
        try:
            self._setup_signatures()
        except AttributeError as e:
            raise PyAIBackendError(_abi_help(_library_path(), f"в библиотеке нет функции {e}"))

    # ----- жизненный цикл -----
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        lib = getattr(self, "lib", None)
        net_id = getattr(self, "net_id", -1)
        if lib is not None and net_id >= 0:
            lib.free_network(net_id)
        self.net_id = -1

    def _setup_signatures(self):
        lib = self.lib
        lib.pyai_create.argtypes = [_INT_P, _INT_P, _FLOAT_P, ctypes.c_int, _NET_CFG_P]
        lib.pyai_create.restype = ctypes.c_int
        lib.free_network.argtypes = [ctypes.c_int]
        lib.free_network.restype = ctypes.c_int
        lib.pyai_move_net.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.pyai_move_net.restype = ctypes.c_int
        lib.pyai_net_device.argtypes = [ctypes.c_int]
        lib.pyai_net_device.restype = ctypes.c_int
        lib.forward_pass.argtypes = [ctypes.c_int, _FLOAT_P, _FLOAT_P]
        lib.forward_pass.restype = ctypes.c_int
        lib.pyai_train_batch.argtypes = [ctypes.c_int, _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.pyai_train_batch.restype = ctypes.c_float
        lib.pyai_eval_loss.argtypes = [ctypes.c_int, _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.pyai_eval_loss.restype = ctypes.c_float
        lib.pyai_param_count.argtypes = [ctypes.c_int]
        lib.pyai_param_count.restype = ctypes.c_int
        lib.pyai_get_weights.argtypes = [ctypes.c_int, _FLOAT_P, ctypes.c_int]
        lib.pyai_get_weights.restype = ctypes.c_int
        lib.pyai_set_weights.argtypes = [ctypes.c_int, _FLOAT_P, ctypes.c_int]
        lib.pyai_set_weights.restype = ctypes.c_int
        lib.save_model_custom.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
        lib.save_model_custom.restype = ctypes.c_int
        lib.load_model_custom.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.load_model_custom.restype = ctypes.c_int
        lib.pyai_last_error.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.pyai_last_error.restype = ctypes.c_int
        lib.pyai_backend_error.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.pyai_backend_error.restype = ctypes.c_int
        lib.pyai_available_backends.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.pyai_available_backends.restype = ctypes.c_int

    # ----- внутренние помощники -----
    def _ensure_loaded(self):
        if self.net_id < 0:
            raise PyAIError("Модель не создана и не загружена. Вызовите create() или load().")

    def _last_error(self):
        buf = ctypes.create_string_buffer(1024)
        self.lib.pyai_last_error(buf, len(buf))
        return buf.value.decode("utf-8", "replace") or "нет подробностей"

    def _set_layers(self, sizes, acts, drops):
        self.layers = [(int(s), int(a)) for s, a in zip(sizes, acts)]
        self.dropouts = [float(d) for d in drops]
        self.input_size = self.layers[0][0]
        self.output_size = self.layers[-1][0]

    @staticmethod
    def _row(values, expected, what):
        try:
            vals = [float(v) for v in values]
        except (TypeError, ValueError):
            raise ValueError(f"{what} должны быть числами")
        if len(vals) != expected:
            raise ValueError(f"Ожидалось {expected} {what}, получено {len(vals)}")
        return vals

    def _invalidate_cache(self):
        self._cache.clear()

    def _check_context(self, values_count):
        limit = self.pricing.max_values_per_request
        if limit is None:
            self._usage["last_context_percent"] = None
            return
        self._usage["last_context_percent"] = min(100.0, values_count / limit * 100.0)
        if values_count > limit:
            raise ValueError(f"В запросе {values_count} значений, лимит {limit} (max_values_per_request)")

    def _place(self):
        """Переносит сеть на выбранное устройство внутри движка."""
        want = 0 if self.device == "cpu" else BACKEND_CODES[self.backend]
        rc = self.lib.pyai_move_net(self.net_id, want)
        if rc == 0:
            return
        if self.device == "gpu" and self._requested == "auto" and self._requested_backend == "auto":
            self.device, self.backend = "cpu", "cpu"  # автоматический выбор: GPU не подошёл, остаёмся на CPU
            self.lib.pyai_move_net(self.net_id, 0)
            return
        if rc == -4:
            raise PyAIBackendError(GPU_UNSUPPORTED_MSG)
        raise PyAIBackendError(f"Не удалось перенести модель на {self.device} ({self.backend}): {self._last_error()}")

    def _install(self, sizes, acts, drops, cstruct, cdict):
        if self._requested == "gpu" and not _gpu_compatible(cdict, acts, drops):
            raise PyAIBackendError(GPU_UNSUPPORTED_MSG)
        n = len(sizes)
        self.close()
        sz = (ctypes.c_int * n)(*sizes)
        ac = (ctypes.c_int * n)(*acts)
        dr = (ctypes.c_float * n)(*drops)
        nid = self.lib.pyai_create(sz, ac, dr, n, ctypes.byref(cstruct))
        if nid < 0:
            raise PyAIError(f"Не удалось создать сеть: {self._last_error()}")
        self.net_id = nid
        self.config = cdict
        self._set_layers(sizes, acts, drops)
        self.history = []
        self.val_history = []
        self.token = None
        self._invalidate_cache()
        self._place()

    # ----- создание -----
    def create(self, layer_sizes, activations=None, lr=0.01, loss="mse", optimizer="sgd",
               dropout=0.0, l2=0.0, momentum=0.9, beta1=0.9, beta2=0.999, eps=1e-8, seed=None,
               weight_decay=None):
        """
        Создаёт сеть, например create([784, 128, 10]).
        activations: 'linear', 'relu', 'sigmoid', 'tanh', 'softmax' (только на выходе), 'leaky_relu', 'gelu'.
        loss: 'mse' или 'cross_entropy' (для него выход - sigmoid или softmax).
        optimizer: 'sgd', 'momentum', 'nesterov', 'adam', 'adamw' или 'amsgrad' (как в torch.optim).
        dropout: число или список по слоям. l2: L2 для sgd/adam, decoupled decay для adamw.
        seed: зерно генератора (инициализация, dropout, перемешивание в fit).
        """
        sizes = [int(s) for s in layer_sizes]
        n = len(sizes)
        if n < 2:
            raise ValueError("Нужно минимум два слоя (вход и выход)")
        if any(s <= 0 for s in sizes):
            raise ValueError("Размеры слоёв должны быть больше нуля")
        acts = [0] + [1] * (n - 2) + [0] if activations is None else [_act_code(a) for a in activations]
        if len(acts) != n:
            raise ValueError("Количество функций активации должно совпадать с количеством слоёв")
        if any(a == 4 for a in acts[:-1]):
            raise ValueError("softmax допустим только на выходном слое")
        if loss in ("cross_entropy", "ce") and acts[-1] not in (2, 4):
            raise ValueError("cross_entropy требует sigmoid или softmax на выходном слое")
        drops = _dropouts(dropout, n)
        if weight_decay is not None:
            l2 = weight_decay
        cstruct, cdict = _make_config(loss, optimizer, lr, l2, momentum, beta1, beta2, eps, seed)
        self._install(sizes, acts, drops, cstruct, cdict)
        return self.net_id

    def create_from_config(self, input_size, output_size, hidden_layers=(), lr=0.01, **kwargs):
        hidden = [int(h) for h in hidden_layers]
        sizes = [int(input_size)] + hidden + [int(output_size)]
        acts = ["linear"] + ["relu"] * len(hidden) + ["linear"]
        return self.create(sizes, activations=acts, lr=lr, **kwargs)

    # ----- предсказание -----
    def predict(self, inputs):
        """
        Прямой проход без dropout. Повторный вызов с тем же входом берётся из кэша (см. usage()).
        """
        self._ensure_loaded()
        x = self._row(inputs, self.input_size, "входов")
        key = tuple(x)
        self._usage["requests"] += 1
        if self._cache_size and key in self._cache:
            self._cache.move_to_end(key)
            out = list(self._cache[key])
            self._usage["cache_hit_values"] += self.input_size
        else:
            xa = (ctypes.c_float * self.input_size)(*x)
            ya = (ctypes.c_float * self.output_size)()
            rc = self.lib.forward_pass(self.net_id, xa, ya)
            if rc != 0:
                raise PyAIError(f"forward_pass вернул ошибку {rc}: {self._last_error()}")
            out = list(ya)
            self._usage["input_values"] += self.input_size
            if self._cache_size:
                self._cache[key] = tuple(out)
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        self._usage["output_values"] += self.output_size
        return out

    def predict_batch(self, rows):
        """Прямой проход для списка примеров. Учитывает лимит max_values_per_request."""
        xs = [self._row(r, self.input_size, "входов") for r in rows]
        self._check_context(sum(len(r) for r in xs))
        return [self.predict(r) for r in xs]

    # ----- обучение -----
    def _train_flat(self, xflat, tflat, n):
        self._invalidate_cache()
        x = (ctypes.c_float * len(xflat))(*xflat)
        t = (ctypes.c_float * len(tflat))(*tflat)
        loss = self.lib.pyai_train_batch(self.net_id, x, t, n, self.input_size, self.output_size)
        if loss < 0:
            raise PyAIError(f"Ошибка обучения: {self._last_error()}")
        return float(loss)

    def train(self, inputs, targets):
        """Один шаг обучения на одном примере. Возвращает loss."""
        self._ensure_loaded()
        x = self._row(inputs, self.input_size, "входов")
        t = self._row(targets, self.output_size, "целевых значений")
        return self._train_flat(x, t, 1)

    def fit(self, inputs, targets, epochs=1, batch_size=1, shuffle=False, seed=None,
            validation=None, patience=None, restore_best=True):
        """
        Обучение на наборе примеров.
        batch_size: размер батча (больше 1 - только на CPU).
        shuffle, seed: перемешивание каждую эпоху; при одинаковом seed результат повторяется.
        validation: (X, Y) для проверки после каждой эпохи. patience: ранняя остановка.
        restore_best: вернуть веса с лучшей проверочной ошибкой.
        Возвращает список средних train-loss. История: ai.history, ai.val_history.
        """
        self._ensure_loaded()
        xs = [self._row(x, self.input_size, "входов") for x in inputs]
        ys = [self._row(t, self.output_size, "целевых значений") for t in targets]
        if len(xs) != len(ys):
            raise ValueError("Количество входов и целевых значений должно совпадать")
        if not xs:
            raise ValueError("Пустой набор данных")
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size должен быть не меньше 1")
        if batch_size > 1 and self.device == "gpu":
            raise PyAIError("батч больше 1 работает только на CPU: вызовите ai.to('cpu')")
        self._check_context(batch_size * (self.input_size + self.output_size))

        vx = vy = None
        if validation is not None:
            vx = [self._row(x, self.input_size, "входов") for x in validation[0]]
            vy = [self._row(t, self.output_size, "целевых значений") for t in validation[1]]
            if len(vx) != len(vy) or not vx:
                raise ValueError("Выборка validation задана неверно")

        rng = random.Random(seed)
        order = list(range(len(xs)))
        history, val_hist = [], []
        best_weights, best_val, bad_epochs = None, float("inf"), 0
        for _ in range(int(epochs)):
            if shuffle:
                rng.shuffle(order)
            total, count = 0.0, 0
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                xflat = [v for i in idx for v in xs[i]]
                tflat = [v for i in idx for v in ys[i]]
                total += self._train_flat(xflat, tflat, len(idx)) * len(idx)
                count += len(idx)
                self._usage["train_input_values"] += len(idx) * self.input_size
                self._usage["train_output_values"] += len(idx) * self.output_size
            history.append(total / count)
            if vx is not None:
                v = self.evaluate(vx, vy)
                val_hist.append(v)
                if v < best_val - 1e-12:
                    best_val, best_weights, bad_epochs = v, self.get_weights(), 0
                else:
                    bad_epochs += 1
                if patience is not None and bad_epochs >= patience:
                    break
        if vx is not None and restore_best and best_weights is not None:
            self.set_weights(best_weights)
        self.history.extend(history)
        self.val_history.extend(val_hist)
        return history

    def evaluate(self, inputs, targets):
        """Средний loss на выборке без обучения."""
        self._ensure_loaded()
        xs = [self._row(x, self.input_size, "входов") for x in inputs]
        ys = [self._row(t, self.output_size, "целевых значений") for t in targets]
        if len(xs) != len(ys) or not xs:
            raise ValueError("Выборка для оценки задана неверно")
        x = (ctypes.c_float * (len(xs) * self.input_size))(*[v for r in xs for v in r])
        t = (ctypes.c_float * (len(ys) * self.output_size))(*[v for r in ys for v in r])
        loss = self.lib.pyai_eval_loss(self.net_id, x, t, len(xs), self.input_size, self.output_size)
        if loss < 0:
            raise PyAIError(f"Ошибка оценки: {self._last_error()}")
        return float(loss)

    def chart(self, path=None, show=False):
        if not self.history:
            raise PyAIError("Нет истории обучения: сначала вызовите fit()")
        return chart(self.history, path=path, show=show)

    # ----- учёт и тарифы -----
    def usage(self):
        """
        Учёт использования и стоимость по тарифам Pricing.
        cost - полная стоимость в единицах тарифа, billable - к оплате после бесплатной квоты,
        free_left - сколько бесплатной квоты осталось.
        """
        p = self.pricing
        u = self._usage
        train_in = u["train_input_values"] if p.bill_training else 0
        train_out = u["train_output_values"] if p.bill_training else 0
        cost = (u["input_values"] * p.input_per_million
                + u["cache_hit_values"] * p.cache_hit_per_million
                + u["output_values"] * p.output_per_million
                + train_in * p.input_per_million
                + train_out * p.output_per_million) / 1_000_000.0
        return {
            "requests": u["requests"],
            "input_values": u["input_values"],
            "cache_hit_values": u["cache_hit_values"],
            "output_values": u["output_values"],
            "train_input_values": u["train_input_values"],
            "train_output_values": u["train_output_values"],
            "cost": cost,
            "free_quota": p.free_quota,
            "free_left": max(0.0, p.free_quota - cost),
            "billable": max(0.0, cost - p.free_quota),
            "last_context_percent": u["last_context_percent"],
            "cache_entries": len(self._cache),
        }

    def reset_usage(self):
        self._usage = _new_counters()

    # ----- веса -----
    def get_weights(self):
        self._ensure_loaded()
        count = self.lib.pyai_param_count(self.net_id)
        buf = (ctypes.c_float * count)()
        if self.lib.pyai_get_weights(self.net_id, buf, count) < 0:
            raise PyAIError(f"Не удалось получить веса: {self._last_error()}")
        return list(buf)

    def set_weights(self, values):
        self._ensure_loaded()
        count = self.lib.pyai_param_count(self.net_id)
        values = [float(v) for v in values]
        if len(values) != count:
            raise ValueError(f"Ожидалось {count} значений весов, получено {len(values)}")
        buf = (ctypes.c_float * count)(*values)
        if self.lib.pyai_set_weights(self.net_id, buf, count) < 0:
            raise PyAIError(f"Не удалось записать веса: {self._last_error()}")
        self._invalidate_cache()

    def export_npz(self, path):
        """Веса в .npz: w0, b0, w1, b1, ... Читается numpy.load(path)."""
        self._ensure_loaded()
        flat = self.get_weights()
        arrays, pos = {}, 0
        for i in range(len(self.layers) - 1):
            ins, outs = self.layers[i][0], self.layers[i + 1][0]
            arrays[f"w{i}"] = (flat[pos:pos + ins * outs], (ins, outs))
            pos += ins * outs
            arrays[f"b{i}"] = (flat[pos:pos + outs], (outs,))
            pos += outs
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
            for name, (values, shape) in arrays.items():
                z.writestr(name + ".npy", _npy_bytes(values, shape))
        return path

    def info(self):
        self._ensure_loaded()
        params = sum(i * o + o for (i, _), (o, _) in zip(self.layers, self.layers[1:]))
        return {
            "device": self.device,
            "backend": self.backend,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "layers": [{"size": s, "activation": ACT_NAMES[a], "dropout": d}
                       for (s, a), d in zip(self.layers, self.dropouts)],
            "params": params,
            "config": dict(self.config),
        }

    # ----- устройство -----
    def to(self, device, backend="auto"):
        """Переносит модель на 'cpu' или 'gpu' (с выбранным бэкендом). Веса переносятся вместе с моделью."""
        if device not in ("cpu", "gpu"):
            raise ValueError("device должен быть 'cpu' или 'gpu'")
        old = (self._requested, self._requested_backend, self.device, self.backend)
        self.device, self.backend = _resolve(self.lib, device, backend)
        self._requested, self._requested_backend = device, backend
        if self.net_id >= 0:
            try:
                self._place()
            except PyAIError:
                self._requested, self._requested_backend, self.device, self.backend = old
                raise
        self._invalidate_cache()
        return self

    # ----- сохранение и загрузка -----
    def save(self, base_filename, quant_level=32):
        """Сохраняет модель вместе с настройками обучения (формат v2). Возвращает имя файла."""
        self._ensure_loaded()
        if quant_level not in QUANT_LEVELS:
            raise ValueError(f"quant_level должен быть одним из {QUANT_LEVELS}")
        out_buf = ctypes.create_string_buffer(OUT_BUF_SIZE)
        rc = self.lib.save_model_custom(self.net_id, os.fspath(base_filename).encode("utf-8"), quant_level, out_buf)
        if rc != 0:
            raise PyAIError(f"Не удалось сохранить модель: {_SAVE_ERRORS.get(rc, 'код ' + str(rc))}")
        final_name = out_buf.value.decode("utf-8")
        if not os.path.exists(final_name):
            raise PyAIError(f"Файл не был создан: {final_name}")
        self.token = write_token(final_name)
        return final_name

    def load(self, filename, interactive=True):
        """Загружает модель (v1 и v2). При несовпадении расширения спрашивает или возвращает False."""
        filename = os.fspath(filename)
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Файл не найден: {filename}")
        expected_buf = ctypes.create_string_buffer(OUT_BUF_SIZE)
        result = self.lib.load_model_custom(filename.encode("utf-8"), expected_buf)
        if result == -2:
            expected_name = expected_buf.value.decode("utf-8")
            print(f"Расширение файла '{filename}' не совпадает с форматом модели.")
            print(f"Ожидаемое имя: {expected_name}")
            if not interactive:
                return False
            if input("Переименовать? (Y/N): ").strip().lower() != "y":
                print("Загрузка отменена.")
                return False
            if os.path.exists(expected_name):
                print(f"Файл {expected_name} уже существует, переименование отменено.")
                return False
            try:
                os.rename(filename, expected_name)
            except OSError as e:
                print(f"Ошибка переименования: {e}")
                return False
            return self.load(expected_name, interactive=interactive)
        if result < 0:
            print(f"Ошибка загрузки '{filename}': {_LOAD_ERRORS.get(result, 'неизвестная ошибка')}.")
            return False

        self.close()
        self.net_id = result
        _, config, layers = _read_header(filename)
        self.config = config
        self._set_layers([s for s, _, _ in layers], [a for _, a, _ in layers], [d for _, _, d in layers])
        self.history = []
        self.val_history = []
        self._invalidate_cache()
        try:
            self._place()
        except PyAIError:
            self.close()
            raise
        try:
            self.token = read_token(filename)
        except PyAIError:
            self.token = None
        return True


# ==========================================
# Матрицы: блочное умножение и сравнение с NumPy
# ==========================================
def matmul(a, b):
    """
    C = A @ B блочным умножением движка. A и B - списки списков (или массивы numpy).
    Возвращает список списков. Для больших матриц лучше использовать NumPy.
    """
    A = [[float(v) for v in row] for row in a]
    B = [[float(v) for v in row] for row in b]
    m, k = len(A), len(A[0]) if A else 0
    if not A or not B or len(B) != k or any(len(r) != k for r in A) or any(len(r) != len(B[0]) for r in B):
        raise ValueError("Размеры матриц не согласованы: A (m x k), B (k x n)")
    n = len(B[0])
    fa = (ctypes.c_float * (m * k))(*[v for r in A for v in r])
    fb = (ctypes.c_float * (k * n))(*[v for r in B for v in r])
    fc = (ctypes.c_float * (m * n))()
    lib = _shared_lib()
    lib.pyai_matmul.argtypes = [_FLOAT_P, _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.pyai_matmul.restype = ctypes.c_int
    if lib.pyai_matmul(fa, fb, fc, m, k, n) != 0:
        raise PyAIError("pyai_matmul вернул ошибку")
    return [list(fc[i * n:(i + 1) * n]) for i in range(m)]


def benchmark_matmul(n=512, repeat=3):
    """
    Замер умножения квадратных матриц n x n: время движка и NumPy (если установлен).
    Возвращает dict. Времена - лучшие из repeat запусков, в секундах.
    """
    lib = _shared_lib()
    lib.pyai_matmul.argtypes = [_FLOAT_P, _FLOAT_P, _FLOAT_P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.pyai_matmul.restype = ctypes.c_int
    rnd = random.Random(0)
    data_a = [rnd.random() for _ in range(n * n)]
    data_b = [rnd.random() for _ in range(n * n)]
    fa = (ctypes.c_float * (n * n))(*data_a)
    fb = (ctypes.c_float * (n * n))(*data_b)
    fc = (ctypes.c_float * (n * n))()
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        lib.pyai_matmul(fa, fb, fc, n, n, n)
        best = min(best, time.perf_counter() - t0)
    result = {"n": n, "pyai_s": best, "numpy_s": None, "ratio": None}
    try:
        import numpy as np
    except ImportError:
        return result
    na = np.array(data_a, dtype=np.float32).reshape(n, n)
    nb = np.array(data_b, dtype=np.float32).reshape(n, n)
    best_np = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        na @ nb
        best_np = min(best_np, time.perf_counter() - t0)
    result["numpy_s"] = best_np
    result["ratio"] = best / best_np if best_np > 0 else None
    return result


# ==========================================
# Файлы: .npz без numpy, график
# ==========================================
def _npy_bytes(values, shape):
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % (repr(tuple(shape)),)
    header_bytes = header.encode("latin1")
    total = 10 + len(header_bytes) + 1
    header_bytes += b" " * ((64 - total % 64) % 64) + b"\n"
    data = struct.pack("<%df" % len(values), *values)
    return b"\x93NUMPY" + b"\x01\x00" + struct.pack("<H", len(header_bytes)) + header_bytes + data


def chart(history, path=None, show=False, title="Ошибка обучения", ylabel="MSE"):
    """График истории обучения. history - список или словарь {'название': [значения]}."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise PyAIError("matplotlib не найден: pip install matplotlib")
    series = history if isinstance(history, dict) else {ylabel: list(history)}
    if not any(len(v) for v in series.values()):
        raise ValueError("Нет данных для графика")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in series.items():
        ax.plot(range(1, len(values) + 1), list(values), label=name)
    ax.set_xlabel("Эпоха")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    if show:
        plt.show()
    return path if path else fig


# ==========================================
# HTTP-сервер
# ==========================================
def model_key(stem):
    """'mymodel@v2_13.0_F32' -> 'mymodel@v2'; 'net_13.0_F32' -> 'net'."""
    return _AUTO_SUFFIX.sub("", stem)


class _Entry:
    def __init__(self, key, file, ai, token):
        self.key = key
        self.name, _, self.version = key.partition("@")
        self.file = file
        self.ai = ai
        self.token = token
        self.lock = threading.Lock()


class ModelRegistry:
    """Загружает модели из папки. Ключ 'mymodel@v2' - конкретная версия, 'mymodel' - последняя."""

    def __init__(self, models_dir, device="auto", backend="auto"):
        if not os.path.isdir(models_dir):
            raise FileNotFoundError(f"Папка с моделями не найдена: {models_dir}")
        self._models = {}
        self.device = None
        self.backend = None
        for fname in sorted(os.listdir(models_dir)):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in MODEL_EXTENSIONS:
                continue
            path = os.path.join(models_dir, fname)
            ai = PyAI(device=device, backend=backend)
            self.device, self.backend = ai.device, ai.backend
            if not ai.load(path, interactive=False):
                ai.close()
                continue
            try:
                token = read_token(path)
            except PyAIError:
                ai.close()
                continue
            key = model_key(stem)
            self._models[key] = _Entry(key, fname, ai, token)
        if not self._models:
            raise PyAIError(f"В папке {models_dir} нет загружаемых моделей с токеном")

    def keys(self):
        return list(self._models)

    def get(self, key):
        if key in self._models:
            return self._models[key]
        candidates = [e for e in self._models.values() if e.name == key]
        return max(candidates, key=lambda e: e.version) if candidates else None

    def describe(self):
        return [
            {"model": e.key, "name": e.name, "version": e.version, "file": e.file,
             "input_size": e.ai.input_size, "output_size": e.ai.output_size,
             "loss": e.ai.config.get("loss"), "optimizer": e.ai.config.get("optimizer"),
             "device": e.ai.device, "backend": e.ai.backend}
            for e in self._models.values()
        ]

    def close(self):
        for e in self._models.values():
            e.ai.close()


class _RateLimiter:
    """Ограничение запросов в минуту на токен (алгоритм корзины)."""

    def __init__(self, per_minute):
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.buckets = {}
        self.lock = threading.Lock()

    def allow(self, key):
        now = time.monotonic()
        with self.lock:
            tokens, last = self.buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self.buckets[key] = (tokens - 1.0, now)
                return True, 0.0
            self.buckets[key] = (tokens, now)
            return False, (1.0 - tokens) / self.rate


class _Handler(BaseHTTPRequestHandler):
    registry = None
    limiter = None
    server_version = "pyai-new/" + VERSION

    def log_message(self, format, *args):
        return

    def _send(self, code, payload, headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _bearer(self):
        header = self.headers.get("Authorization", "")
        return header[len("Bearer "):].strip() if header.startswith("Bearer ") else None

    def _entry_and_token_ok(self, key):
        entry = self.registry.get(unquote(key))
        if entry is None:
            self._send(404, {"error": "model not found"})
            return None
        token = self._bearer()
        if token is None or not hmac.compare_digest(token.encode("utf-8"), entry.token.encode("utf-8")):
            self._send(401, {"error": "invalid or missing token"})
            return None
        return entry

    def do_GET(self):
        path = self.path.split("?")[0].strip("/").split("/")
        if self.path == "/health":
            self._send(200, {"status": "ok", "device": self.registry.device, "backend": self.registry.backend,
                             "models": len(self.registry.keys()), "version": VERSION})
        elif self.path == "/models":
            self._send(200, {"models": self.registry.describe()})
        elif len(path) == 3 and path[0] == "models" and path[2] == "usage":
            entry = self._entry_and_token_ok(path[1])
            if entry is not None:
                self._send(200, {"usage": entry.ai.usage()})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        if len(parts) != 3 or parts[0] != "models" or parts[2] != "predict":
            self._send(404, {"error": "not found"})
            return
        entry = self._entry_and_token_ok(parts[1])
        if entry is None:
            return
        if self.limiter is not None:
            allowed, wait = self.limiter.allow(entry.token)
            if not allowed:
                self._send(429, {"error": "rate limit exceeded"}, {"Retry-After": str(max(1, int(wait) + 1))})
                return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._send(400, {"error": "empty body"})
            return
        if length > MAX_BODY_BYTES:
            self._send(413, {"error": "body too large"})
            return
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            inputs = data["inputs"]
        except (ValueError, KeyError, TypeError):
            self._send(400, {"error": 'expected JSON: {"inputs": [...]}'})
            return
        try:
            with entry.lock:
                outputs = entry.ai.predict(inputs)
        except (PyAIError, ValueError, TypeError) as e:
            self._send(400, {"error": str(e)})
            return
        self._send(200, {"outputs": outputs})


def create_server(models_dir, host="127.0.0.1", port=8000, device="auto", backend="auto", rate_limit_per_min=120):
    registry = ModelRegistry(models_dir, device, backend)
    limiter = _RateLimiter(rate_limit_per_min) if rate_limit_per_min and rate_limit_per_min > 0 else None
    handler = type("PyAIHandler", (_Handler,), {"registry": registry, "limiter": limiter})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.registry = registry
    return httpd


def serve(models_dir, host="127.0.0.1", port=8000, device="auto", backend="auto", rate_limit_per_min=120):
    """
    Сервер (блокирующий вызов):
      GET  /health, GET /models
      GET  /models/<ключ>/usage      учёт, нужен токен модели
      POST /models/<ключ>/predict    заголовок Authorization: Bearer <токен>, тело {"inputs": [...]}
    """
    httpd = create_server(models_dir, host, port, device, backend, rate_limit_per_min)
    print(f"pyai-new {VERSION}: http://{host}:{port}")
    print(f"устройство: {httpd.registry.device} ({httpd.registry.backend}), моделей: {len(httpd.registry.keys())}")
    if host not in LOOPBACK_HOSTS:
        print("ВНИМАНИЕ: сервер доступен из сети. Запросы идут по HTTP без шифрования,")
        print("для внешнего доступа поставьте перед сервером HTTPS-прокси (nginx, Caddy).")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        httpd.registry.close()


def main(argv=None):
    """Запуск: python -c "import pyai_new; pyai_new.main()" --models ./models --port 8000"""
    p = argparse.ArgumentParser(description="HTTP-сервер для моделей pyai-new")
    p.add_argument("--models", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto", choices=list(DEVICES))
    p.add_argument("--backend", default="auto", choices=list(BACKENDS))
    p.add_argument("--rate-limit", type=int, default=120, help="запросов в минуту на токен (0 - без ограничения)")
    args = p.parse_args(argv)
    serve(args.models, args.host, args.port, args.device, args.backend, args.rate_limit)


# ==========================================
# Память: оценка размера моделей
# ==========================================
BYTES_PER_WEIGHT = {32: 4.0, 8: 1.0, 4: 0.5, 2: 0.25}


def model_size_bytes(num_params, quant_level=32):
    """Размер весов в байтах (без буферов обучения и служебных данных)."""
    if quant_level not in BYTES_PER_WEIGHT:
        raise ValueError(f"quant_level должен быть одним из {tuple(BYTES_PER_WEIGHT)}")
    return int(num_params * BYTES_PER_WEIGHT[quant_level])


def size_report(num_params):
    """Размер весов в ГБ для каждого уровня квантования."""
    names = {32: "F32", 8: "Q8", 4: "Q4", 2: "Q2"}
    return {names[q]: model_size_bytes(num_params, q) / 1e9 for q in (32, 8, 4, 2)}


# ==========================================
# MoE: смесь экспертов
# ==========================================
def _mse(a, b):
    return sum((p - q) ** 2 for p, q in zip(a, b)) / len(a)


class MoE:
    """
    Смесь экспертов. Маршрутизатор (softmax + cross_entropy) выбирает top_k экспертов для входа,
    выход - взвешенная сумма ответов выбранных экспертов.

    Обучение (каждую эпоху):
      1. каждый пример относится к эксперту с наименьшей ошибкой на нём;
      2. эксперт учится на своих примерах;
      3. маршрутизатор учится предсказывать этот выбор.
    Балансировки нагрузки нет: если один эксперт выигрывает почти всё, остальные почти не учатся.
    Смотрите usage_counts.
    """

    def __init__(self, input_size, output_size, n_experts=4, expert_hidden=(16,), router_hidden=(8,),
                 top_k=1, device="auto", seed=0, lr_expert=0.05, lr_router=0.05):
        if n_experts < 2:
            raise ValueError("Нужно минимум два эксперта")
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k должен быть от 1 до n_experts")
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.expert_hidden = [int(h) for h in expert_hidden]
        self.router_hidden = [int(h) for h in router_hidden]
        self.device = device
        self.seed = int(seed)
        self.usage_counts = [0] * self.n_experts

        self.router = PyAI(device=device)
        self.router.create([self.input_size] + self.router_hidden + [self.n_experts],
                           activations=["linear"] + ["relu"] * len(self.router_hidden) + ["softmax"],
                           loss="cross_entropy", lr=lr_router, seed=self.seed)
        self.experts = []
        for i in range(self.n_experts):
            e = PyAI(device=device)
            e.create([self.input_size] + self.expert_hidden + [self.output_size],
                     activations=["linear"] + ["relu"] * len(self.expert_hidden) + ["linear"],
                     lr=lr_expert, seed=self.seed + 1 + i)
            self.experts.append(e)

    def route(self, x):
        """Выбранные эксперты (top_k) и вероятности маршрутизатора для входа x."""
        probs = self.router.predict(x)
        order = sorted(range(self.n_experts), key=lambda i: -probs[i])
        return order[:self.top_k], probs

    def predict(self, x):
        x = [float(v) for v in x]
        chosen, probs = self.route(x)
        total = sum(probs[i] for i in chosen) or 1.0
        out = [0.0] * self.output_size
        for i in chosen:
            y = self.experts[i].predict(x)
            w = probs[i] / total
            for j in range(self.output_size):
                out[j] += w * y[j]
        return out

    def evaluate(self, inputs, targets):
        """Средняя MSE по выборке."""
        errs = [_mse(self.predict(x), [float(v) for v in y]) for x, y in zip(inputs, targets)]
        return sum(errs) / len(errs)

    def fit(self, inputs, targets, epochs=1):
        """Обучение. Возвращает список MSE по эпохам (после каждой эпохи)."""
        xs = [[float(v) for v in x] for x in inputs]
        ys = [[float(v) for v in y] for y in targets]
        if len(xs) != len(ys) or not xs:
            raise ValueError("Пустой или несогласованный набор данных")
        history = []
        for _ in range(int(epochs)):
            assign = []
            for x, y in zip(xs, ys):
                errs = [_mse(e.predict(x), y) for e in self.experts]
                assign.append(min(range(self.n_experts), key=lambda i: errs[i]))
            for x, y, b in zip(xs, ys, assign):
                self.experts[b].train(x, y)
                self.usage_counts[b] += 1
            for x, b in zip(xs, assign):
                target = [0.0] * self.n_experts
                target[b] = 1.0
                self.router.train(x, target)
            history.append(self.evaluate(xs, ys))
        return history

    def save(self, folder, quant_level=32):
        """Сохраняет маршрутизатор, экспертов и manifest moe.json в папку."""
        os.makedirs(folder, exist_ok=True)
        files = {"router": os.path.basename(self.router.save(os.path.join(folder, "router"), quant_level)),
                 "experts": [os.path.basename(e.save(os.path.join(folder, f"expert_{i}"), quant_level))
                             for i, e in enumerate(self.experts)]}
        manifest = {"type": "moe", "version": VERSION, "input_size": self.input_size,
                    "output_size": self.output_size, "n_experts": self.n_experts, "top_k": self.top_k,
                    "router_hidden": self.router_hidden, "expert_hidden": self.expert_hidden, "files": files}
        with open(os.path.join(folder, "moe.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        return folder

    @classmethod
    def load(cls, folder, device="auto"):
        with open(os.path.join(folder, "moe.json"), encoding="utf-8") as f:
            m = json.load(f)
        if m.get("type") != "moe":
            raise PyAIError("В папке нет модели MoE (moe.json)")
        obj = cls.__new__(cls)
        obj.input_size = m["input_size"]
        obj.output_size = m["output_size"]
        obj.n_experts = m["n_experts"]
        obj.top_k = m["top_k"]
        obj.router_hidden = m["router_hidden"]
        obj.expert_hidden = m["expert_hidden"]
        obj.device = device
        obj.seed = 0
        obj.usage_counts = [0] * obj.n_experts
        obj.router = PyAI(device=device)
        if not obj.router.load(os.path.join(folder, m["files"]["router"]), interactive=False):
            raise PyAIError("Не удалось загрузить маршрутизатор MoE")
        obj.experts = []
        for name in m["files"]["experts"]:
            e = PyAI(device=device)
            if not e.load(os.path.join(folder, name), interactive=False):
                raise PyAIError(f"Не удалось загрузить эксперта {name}")
            obj.experts.append(e)
        return obj


# ==========================================
# Агент: инструменты и цикл действий
# ==========================================
class ToolError(Exception):
    """Инструмент не смог выполнить действие. Текст передаётся агенту как наблюдение."""


class AgentResult:
    def __init__(self, answer, steps, finished, reason):
        self.answer = answer
        self.steps = steps
        self.finished = finished
        self.reason = reason       # 'final' или 'max_steps'

    def __repr__(self):
        return f"AgentResult(finished={self.finished}, reason={self.reason!r}, steps={len(self.steps)})"


def _first_json_object(text):
    m = re.search(r"\{.*\}", text, re.S)
    return m.group(0) if m else None


def _parse_action(raw):
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    for candidate in (text, _first_json_object(text)):
        if candidate is None:
            continue
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


_CALC_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calc(expr):
    """Арифметика без eval: числа, + - * / ** % и скобки. Имена, вызовы и прочее запрещены."""
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError:
        raise ValueError("некорректное выражение")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _CALC_OPS:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("слишком большая степень")
            return _CALC_OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _CALC_OPS:
            return _CALC_OPS[type(n.op)](ev(n.operand))
        raise ValueError("разрешена только арифметика с числами")

    return ev(tree)


class Agent:
    """
    Агент: политика на каждом шаге выбирает инструмент или выдаёт ответ.

    policy(task, steps, tools) возвращает строку JSON или dict:
        {"tool": "имя", "args": {...}}  - вызвать инструмент, результат придёт как наблюдение
        {"final": "ответ"}              - завершить
    Инструменты доступны только зарегистрированные явно. Доступа к файлам и командам системы нет.
    """

    def __init__(self, policy, max_steps=8, tool_timeout=10.0):
        self.policy = policy
        self.max_steps = int(max_steps)
        self.tool_timeout = float(tool_timeout)
        self._tools = {}

    def add_tool(self, name, func, description="", params=None):
        if name in self._tools:
            raise ValueError(f"инструмент {name!r} уже зарегистрирован")
        self._tools[name] = {"func": func, "description": description, "params": params or {}}

    def tool(self, name=None, description="", params=None):
        """Декоратор: @agent.tool(description=..., params=...)."""
        def deco(fn):
            self.add_tool(name or fn.__name__, fn, description or (fn.__doc__ or "").strip(), params)
            return fn
        return deco

    def tools_spec(self):
        return [{"name": n, "description": t["description"], "params": t["params"]}
                for n, t in self._tools.items()]

    def _call(self, name, args):
        import concurrent.futures as cf
        ex = cf.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(self._tools[name]["func"], **args)
        try:
            return fut.result(timeout=self.tool_timeout)
        except cf.TimeoutError:
            raise ToolError(f"инструмент не ответил за {self.tool_timeout} с")
        finally:
            ex.shutdown(wait=False)

    def run(self, task):
        steps = []
        for _ in range(self.max_steps):
            raw = self.policy(task, list(steps), self.tools_spec())
            action = _parse_action(raw)
            if action is None:
                steps.append({"action": raw, "observation": "ошибка: ответ должен быть JSON-объектом"})
                continue
            if "final" in action:
                return AgentResult(str(action["final"]), steps, True, "final")
            name = action.get("tool")
            args = action.get("args", {}) or {}
            if name not in self._tools:
                obs = f"ошибка: нет инструмента {name!r}"
            elif not isinstance(args, dict):
                obs = "ошибка: args должны быть объектом"
            else:
                try:
                    obs = str(self._call(name, args))
                except ToolError as e:
                    obs = f"ошибка инструмента: {e}"
                except Exception as e:
                    obs = f"ошибка инструмента: {type(e).__name__}: {e}"
            steps.append({"action": action, "observation": obs})
        return AgentResult(None, steps, False, "max_steps")


def prompt_policy(generate):
    """
    Политика на основе текстовой модели. generate(prompt) -> строка (ответ модели).
    Сюда подключается любая языковая модель: своя, внешний API или локальная.
    """
    def policy(task, steps, tools):
        lines = [
            "Ты агент. Отвечай ТОЛЬКО одним JSON-объектом.",
            'Вызов инструмента: {"tool": "имя", "args": {...}}',
            'Завершение: {"final": "ответ"}',
            "Инструменты:",
        ]
        for t in tools:
            lines.append(f"- {t['name']}: {t['description']} args={json.dumps(t['params'], ensure_ascii=False)}")
        lines.append(f"Задача: {task}")
        for s in steps:
            lines.append(f"Действие: {json.dumps(s['action'], ensure_ascii=False)}")
            lines.append(f"Результат: {s['observation']}")
        return generate("\n".join(lines))
    return policy


# ==========================================
# Трансформерный блок (только инференс)
# ==========================================
def _add(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def _add_bias(A, b):
    return [[v + bb for v, bb in zip(r, b)] for r in A]


def _transpose(A):
    return [list(col) for col in zip(*A)]


def _layer_norm(X, gamma, beta, eps=1e-5):
    d = len(X[0])
    out = []
    for row in X:
        mean = sum(row) / d
        var = sum((v - mean) ** 2 for v in row) / d
        inv = 1.0 / math.sqrt(var + eps)
        out.append([gamma[j] * (row[j] - mean) * inv + beta[j] for j in range(d)])
    return out


def _gelu(v):
    return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))


class TransformerBlock:
    """
    Блок декодера с предварительной нормализацией (pre-LN):
        x = x + Attention(LayerNorm(x))
        x = x + FFN(LayerNorm(x))         FFN: Linear -> GELU -> Linear
    Многоголовое внимание. causal=True: токен видит только предыдущие токены.

    Только инференс: обучения через внимание пока нет.
    Матричные умножения идут через блочное умножение движка (CPU).
    """

    def __init__(self, d_model, n_heads, d_ff=None, causal=True, seed=0):
        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model и n_heads должны быть больше нуля")
        if d_model % n_heads:
            raise ValueError("d_model должен делиться на n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_ff = int(d_ff) if d_ff else 4 * self.d_model
        self.causal = bool(causal)
        self.params = self._init_params(int(seed))

    def _init_params(self, seed):
        rnd = random.Random(seed)
        d, f = self.d_model, self.d_ff

        def mat(rows, cols):
            s = math.sqrt(6.0 / (rows + cols))
            return [[rnd.uniform(-s, s) for _ in range(cols)] for _ in range(rows)]

        return {
            "ln1_g": [1.0] * d, "ln1_b": [0.0] * d,
            "Wq": mat(d, d), "Wk": mat(d, d), "Wv": mat(d, d), "Wo": mat(d, d), "bo": [0.0] * d,
            "ln2_g": [1.0] * d, "ln2_b": [0.0] * d,
            "W1": mat(d, f), "b1": [0.0] * f, "W2": mat(f, d), "b2": [0.0] * d,
        }

    def _attention(self, h):
        p = self.params
        T, d, dh = len(h), self.d_model, self.d_head
        Q = matmul(h, p["Wq"])
        K = matmul(h, p["Wk"])
        V = matmul(h, p["Wv"])
        scale = 1.0 / math.sqrt(dh)
        concat = [[0.0] * d for _ in range(T)]
        for head in range(self.n_heads):
            lo, hi = head * dh, (head + 1) * dh
            Qh = [r[lo:hi] for r in Q]
            Kh = [r[lo:hi] for r in K]
            Vh = [r[lo:hi] for r in V]
            scores = matmul(Qh, _transpose(Kh))
            for i in range(T):
                row = [v * scale for v in scores[i]]
                if self.causal:
                    for j in range(i + 1, T):
                        row[j] = -1e30
                m = max(row)
                exps = [math.exp(v - m) for v in row]
                total = sum(exps)
                scores[i] = [e / total for e in exps]
            out = matmul(scores, Vh)
            for i in range(T):
                concat[i][lo:hi] = out[i]
        return _add_bias(matmul(concat, p["Wo"]), p["bo"])

    def forward(self, x):
        """x: список токенов (каждый - вектор длины d_model). Возвращает список того же вида."""
        X = [[float(v) for v in row] for row in x]
        if not X or any(len(r) != self.d_model for r in X):
            raise ValueError(f"Ожидалась последовательность токенов длины d_model={self.d_model}")
        p = self.params
        X = _add(X, self._attention(_layer_norm(X, p["ln1_g"], p["ln1_b"])))
        h = _layer_norm(X, p["ln2_g"], p["ln2_b"])
        f = [[_gelu(v) for v in r] for r in _add_bias(matmul(h, p["W1"]), p["b1"])]
        return _add(X, _add_bias(matmul(f, p["W2"]), p["b2"]))

    def to_dict(self):
        return {"type": "transformer_block", "version": VERSION, "d_model": self.d_model,
                "n_heads": self.n_heads, "d_ff": self.d_ff, "causal": self.causal, "params": self.params}

    @classmethod
    def from_dict(cls, data):
        if data.get("type") != "transformer_block":
            raise PyAIError("Это не файл трансформерного блока")
        obj = cls(data["d_model"], data["n_heads"], data["d_ff"], data["causal"])
        obj.params = {}
        for k, v in data["params"].items():
            if v and isinstance(v[0], list):
                obj.params[k] = [[float(x) for x in row] for row in v]
            else:
                obj.params[k] = [float(x) for x in v]
        return obj

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ==========================================
# GGUF: чтение тензоров (F32, F16, Q4_0, Q8_0)
# ==========================================
GGUF_TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0"}


def _gguf_setup(lib):
    if getattr(lib, "_gguf_ready", False):
        return
    lib.pyai_gguf_open.argtypes = [ctypes.c_char_p]
    lib.pyai_gguf_open.restype = ctypes.c_int
    lib.pyai_gguf_close.argtypes = [ctypes.c_int]
    lib.pyai_gguf_close.restype = ctypes.c_int
    lib.pyai_gguf_num_tensors.argtypes = [ctypes.c_int]
    lib.pyai_gguf_num_tensors.restype = ctypes.c_int
    lib.pyai_gguf_tensor_info.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                          ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                          ctypes.POINTER(ctypes.c_longlong)]
    lib.pyai_gguf_tensor_info.restype = ctypes.c_int
    lib.pyai_gguf_read_f32.argtypes = [ctypes.c_int, ctypes.c_int, _FLOAT_P, ctypes.c_longlong]
    lib.pyai_gguf_read_f32.restype = ctypes.c_longlong
    lib.pyai_gguf_meta_str.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int]
    lib.pyai_gguf_meta_str.restype = ctypes.c_int
    lib.pyai_gguf_meta_int.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_longlong)]
    lib.pyai_gguf_meta_int.restype = ctypes.c_int
    lib._gguf_ready = True


def _lib_error(lib):
    buf = ctypes.create_string_buffer(1024)
    lib.pyai_last_error(buf, len(buf))
    return buf.value.decode("utf-8", "replace") or "нет подробностей"


class GGUFFile:
    """
    Чтение GGUF-файла: метаданные и тензоры типов F32, F16, Q4_0, Q8_0.
    Деквантование выполняется в C++ по формулам ggml. Остальные типы (K-кванты и др.) пока не читаются.

    Порядок элементов тензора: ne[0] (первое измерение) меняется быстрее всех, как в GGUF.
    read_matrix() возвращает строки длины dims[0]: строк dims[1].
    """

    def __init__(self, path):
        self._lib = _shared_lib()
        _gguf_setup(self._lib)
        self._h = self._lib.pyai_gguf_open(os.fspath(path).encode("utf-8"))
        if self._h < 0:
            raise PyAIError(f"Не удалось открыть GGUF: {_lib_error(self._lib)}")
        self.path = os.fspath(path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        if getattr(self, "_h", -1) >= 0:
            self._lib.pyai_gguf_close(self._h)
            self._h = -1

    def meta(self, key):
        """Значение метаданных: строка или целое число; None, если ключа нет."""
        kb = key.encode("utf-8")
        n = self._lib.pyai_gguf_meta_str(self._h, kb, None, 0)
        if n >= 0:
            buf = ctypes.create_string_buffer(n + 1)
            self._lib.pyai_gguf_meta_str(self._h, kb, buf, n + 1)
            return buf.value.decode("utf-8", "replace")
        out = ctypes.c_longlong()
        if self._lib.pyai_gguf_meta_int(self._h, kb, ctypes.byref(out)) == 0:
            return out.value
        return None

    def tensors(self):
        """Список тензоров: имя, тип, размеры (ne), число элементов."""
        result = []
        n = self._lib.pyai_gguf_num_tensors(self._h)
        for i in range(n):
            name = ctypes.create_string_buffer(256)
            typ, ndims = ctypes.c_int(), ctypes.c_int()
            dims = (ctypes.c_longlong * 4)()
            if self._lib.pyai_gguf_tensor_info(self._h, i, name, len(name), ctypes.byref(typ),
                                               ctypes.byref(ndims), dims) != 0:
                raise PyAIError(_lib_error(self._lib))
            shape = [dims[d] for d in range(ndims.value)]
            elements = 1
            for v in shape:
                elements *= v
            result.append({"index": i, "name": name.value.decode("utf-8"),
                           "type": GGUF_TYPE_NAMES.get(typ.value, f"type_{typ.value}"),
                           "shape": shape, "elements": elements})
        return result

    def _index(self, name):
        for t in self.tensors():
            if t["name"] == name:
                return t
        raise KeyError(f"нет тензора {name!r}")

    def read(self, name):
        """Тензор как плоский список float (порядок ne[0] быстрее всех)."""
        info = self._index(name)
        buf = (ctypes.c_float * info["elements"])()
        got = self._lib.pyai_gguf_read_f32(self._h, info["index"], buf, info["elements"])
        if got < 0:
            raise PyAIError(f"Не удалось прочитать {name}: {_lib_error(self._lib)}")
        return list(buf)

    def read_matrix(self, name):
        """Двумерный тензор как список строк (dims[1] строк по dims[0] значений)."""
        info = self._index(name)
        if len(info["shape"]) != 2:
            raise ValueError(f"{name} не двумерный: shape={info['shape']}")
        cols, rows = info["shape"]
        flat = self.read(name)
        return [flat[r * cols:(r + 1) * cols] for r in range(rows)]


# ==========================================
# LLaMA: инференс на CPU из GGUF (предрелиз 0.9.0)
# ==========================================
def _llama_setup(lib):
    if getattr(lib, "_llama_ready", False):
        return
    lib.pyai_llama_open.argtypes = [ctypes.c_int]
    lib.pyai_llama_open.restype = ctypes.c_int
    lib.pyai_llama_close.argtypes = [ctypes.c_int]
    lib.pyai_llama_close.restype = ctypes.c_int
    lib.pyai_llama_info.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 4
    lib.pyai_llama_info.restype = ctypes.c_int
    lib.pyai_llama_reset.argtypes = [ctypes.c_int]
    lib.pyai_llama_reset.restype = ctypes.c_int
    lib.pyai_llama_step.argtypes = [ctypes.c_int, ctypes.c_int, _FLOAT_P, ctypes.c_int]
    lib.pyai_llama_step.restype = ctypes.c_int
    lib._llama_ready = True


_LLAMA_STEP_ERRORS = {
    -1: "неверная модель",
    -2: "токен вне словаря",
    -3: "буфер логитов мал",
    -4: "контекст полон: вызовите reset()",
}


class LlamaModel:
    """
    Модель LLaMA из GGUF: инференс на CPU, вычисления в float32.

    Вход - номера токенов (токенизатора пока нет). Выход - логиты следующего токена.
    Генерация жадная: generate() берёт токен с максимальным логитом.
    Веса тензоров F32, F16, Q4_0, Q8_0 раскладываются в float32 в памяти: модель занимает
    примерно 4 байта на параметр. Контекст выделяется заранее по llama.context_length.
    """

    def __init__(self, path):
        self._lib = _shared_lib()
        _llama_setup(self._lib)
        _gguf_setup(self._lib)
        with GGUFFile(path) as g:
            self._m = self._lib.pyai_llama_open(g._h)
        if self._m < 0:
            raise PyAIError(f"Не удалось открыть модель LLaMA: {_lib_error(self._lib)}")
        vocab, dim, n_layer, n_ctx = (ctypes.c_int() for _ in range(4))
        self._lib.pyai_llama_info(self._m, ctypes.byref(vocab), ctypes.byref(dim),
                                  ctypes.byref(n_layer), ctypes.byref(n_ctx))
        self.vocab_size = vocab.value
        self.dim = dim.value
        self.n_layer = n_layer.value
        self.context_length = n_ctx.value
        self._pos = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        if getattr(self, "_m", -1) >= 0:
            self._lib.pyai_llama_close(self._m)
            self._m = -1

    def reset(self):
        """Очищает контекст (KV-кэш). Следующий токен начнёт новую последовательность."""
        self._lib.pyai_llama_reset(self._m)
        self._pos = 0

    def step(self, token):
        """Добавляет токен в контекст и возвращает логиты следующего токена (список длины vocab_size)."""
        buf = (ctypes.c_float * self.vocab_size)()
        r = self._lib.pyai_llama_step(self._m, int(token), buf, self.vocab_size)
        if r < 0:
            raise PyAIError(f"LLaMA: {_LLAMA_STEP_ERRORS.get(r, _lib_error(self._lib))}")
        self._pos += 1
        return list(buf)

    def feed(self, tokens):
        """Пропускает последовательность токенов через модель. Возвращает логиты после последнего токена."""
        logits = None
        for t in tokens:
            logits = self.step(t)
        if logits is None:
            raise ValueError("Пустая последовательность токенов")
        return logits

    def generate(self, prompt_tokens, max_new_tokens=16, eos_token=None):
        """Жадная генерация продолжения промпта (списка номеров токенов). Возвращает новые токены."""
        self.reset()
        logits = self.feed(prompt_tokens)
        out = []
        for _ in range(int(max_new_tokens)):
            nxt = max(range(len(logits)), key=logits.__getitem__)
            out.append(nxt)
            if eos_token is not None and nxt == eos_token:
                break
            logits = self.step(nxt)
        return out


# ==========================================
# MNIST: чтение файлов IDX (как в torchvision / исходном формате MNIST)
# ==========================================
def _find_idx(folder, name):
    for cand in (name, name + ".gz"):
        path = os.path.join(folder, cand)
        if os.path.exists(path):
            return path
    raise PyAIError(f"Не найден файл {name} (или {name}.gz) в папке {folder}")


def load_idx(path):
    """Читает байтовый файл IDX (тип 0x08). Возвращает (размеры, байты данных). .gz читается как gzip."""
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        data = f.read()
    if len(data) < 4 or data[0] != 0 or data[1] != 0:
        raise PyAIError(f"Файл {path} не в формате IDX")
    if data[2] != 0x08:
        raise PyAIError("поддерживаются только байтовые IDX-файлы (тип 0x08)")
    ndim = data[3]
    if ndim < 1 or len(data) < 4 + 4 * ndim:
        raise PyAIError(f"повреждённый заголовок IDX в {path}")
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    count = 1
    for d in dims:
        count *= d
    payload = data[4 + 4 * ndim:]
    if len(payload) != count:
        raise PyAIError(f"в {path} {len(payload)} байт, ожидалось {count}")
    return dims, payload


def load_mnist(folder, split="train", normalize=True, limit=None):
    """
    Загружает MNIST из папки с файлами IDX (с .gz или без).
    Возвращает (X, y): X - список векторов длиной 784 (значения 0..1 при normalize=True), y - список меток.
    limit - сколько первых примеров взять (весь набор в памяти как списки Python занимает много RAM).
    """
    names = {"train": ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
             "test": ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}
    if split not in names:
        raise ValueError("split должен быть 'train' или 'test'")
    img_dims, img = load_idx(_find_idx(folder, names[split][0]))
    lab_dims, lab = load_idx(_find_idx(folder, names[split][1]))
    if len(img_dims) != 3 or len(lab_dims) != 1:
        raise PyAIError("ожидались файлы изображений (3 измерения) и меток (1 измерение)")
    n, rows, cols = img_dims
    if lab_dims[0] != n:
        raise PyAIError("число изображений и меток не совпадает")
    n = n if limit is None else min(n, int(limit))
    pix = rows * cols
    X = []
    for i in range(n):
        row = img[i * pix:(i + 1) * pix]
        X.append([b / 255.0 for b in row] if normalize else list(row))
    y = list(lab[:n])
    return X, y
