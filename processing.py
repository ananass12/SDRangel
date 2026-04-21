import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import correlate
from scipy.ndimage import gaussian_filter1d

def int_to_bit_array(val, width):
    bits = [(val >> i) & 1 for i in range(width - 1, -1, -1)]
    return np.array(bits, dtype=int)

#FILENAME = '465996kHz.wav' - созвездие плохое
#FILENAME = '465987kHz.wav' - созвездие BPSK
#FILENAME ='22-11-33_465996kHz.wav'  - диапазон [126, 129]
#FILENAME ='20-30-05_465987kHz.wav'
FILENAME ='22-11-33_465996kHz.wav'
CUTOFF_LOW = 500      # Нижняя частота среза
CUTOFF_HIGH = 15000   # Верхняя частота среза
FILTER_ORDER = 4       # Порядок фильтра Баттерворта
SPS = 4
SYNC_WORD = 0x930B51DE
PREAMBLE_HEX = 0xAAAAAAAA
MIN_CORR = 21         # порог корреляции
DISTANCE = 32          # Расстояние между PRE и SYNC в отсчетах
BITRATE = 9600
FS = 39062

PREAMBLE = int_to_bit_array(PREAMBLE_HEX, 32)
SYNC_BITS = int_to_bit_array(SYNC_WORD, 32)

preamble_ref = PREAMBLE.astype(float)
sync_ref = SYNC_BITS.astype(float)

print("ЭТАП 1: Чтение данных и нормализация")

try:
    fs, data_raw_int = wavfile.read(FILENAME)

    if data_raw_int.dtype == np.int16:
        data_raw = data_raw_int.astype(np.float64) / 32768.0
    elif data_raw_int.dtype == np.int32:
        data_raw = data_raw_int.astype(np.float64) / 2147483648.0
    else:
        # Если уже float
        data_raw = data_raw_int.astype(np.float64)

except Exception as e:
    print(f"Ошибка чтения файла: {e}")

print(f"Тип данных: {data_raw.dtype}")
print(f"Размер данных: {data_raw.shape}")
print(f"Min/max: {data_raw.min()}/{data_raw.max()}")

plt.figure()
plt.plot(data_raw)
plt.title('WAV сигнал')
plt.xlabel('Сэмплы')
plt.ylabel('Амплитуда')
plt.grid(True)

if data_raw.ndim == 2:
    # Стерео: левый канал = I, правый = Q
    I_raw = data_raw[:, 0]
    Q_raw = data_raw[:, 1]
elif data_raw.ndim == 1:
    # Моно с чередованием I/Q
    if len(data_raw) % 2 != 0:
        raise ValueError("Нечетная длина массива для I/Q разделения")
    I_raw = data_raw[0::2].astype(np.float64)
    Q_raw = data_raw[1::2].astype(np.float64)
else:
    raise ValueError(f"Неподдерживаемая размерность: {data_raw.ndim}")

def normalize_signal(signal):
    min_val = np.min(signal)
    max_val = np.max(signal)
    # Формула: 2 * (x - min) / (max - min) - 1
    normalized = 2 * (signal - min_val) / (max_val - min_val) - 1
    return normalized

# Нормировка в диапазон [-1, 1]
#I_norm = I_raw / 127.5
#Q_norm = Q_raw / 127.5

I_norm = normalize_signal(I_raw)
Q_norm = normalize_signal(Q_raw)

print(f"   I диапазон: [{I_norm.min():.4f}, {I_norm.max():.4f}]")
print(f"   Q диапазон: [{Q_norm.min():.4f}, {Q_norm.max():.4f}]")
print(f"   Количество отсчетов: {len(I_norm)}")

plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.scatter(I_raw[::10], Q_raw[::10], s=40, alpha=0.3, color = "red")
plt.title("Созвездие сырое")
plt.xlabel("I")
plt.ylabel("Q")
plt.grid(True)
plt.axis('equal')

plt.subplot(1, 2, 2)
plt.scatter(I_norm[::10], Q_norm[::10], s=40, alpha=0.3, color = "red")
plt.title("Созвездие нормализованное")
plt.xlabel("I")
plt.ylabel("Q")
plt.grid(True)
plt.axis('equal')
plt.tight_layout()
plt.show()

complex_signal = I_norm + 1j * Q_norm

print("ЭТАП 2: GFSK демодуляция (фильтрация + демодуляция)")

# Умножаем текущий сэмпл на сопряженный предыдущий
conjugate_product = np.conj(complex_signal[:-1]) * complex_signal[1:]

# Извлекаем фазу
instantaneous_freq = np.angle(conjugate_product)

# Обрезаем сигнал до кратного sps
num_samples = len(instantaneous_freq)
num_symbols = num_samples // SPS
freq_trimmed = instantaneous_freq[:num_symbols * SPS]

# Матрица: строки - символы, столбцы - сэмплы внутри символа
freq_matrix = freq_trimmed.reshape((num_symbols, SPS))

# Интегрируем энергию частоты за каждый символ
symbol_energy = np.sum(freq_matrix, axis=1)

binary = (symbol_energy > 0).astype(int)
signal_demod = binary

plt.figure()
plt.plot(signal_demod)
plt.title('Сигнал после демодуляции')
plt.xlabel('Биты')
plt.ylabel('Амплитуда')
plt.grid(True)

# Полосовой фильтр
# nyq = fs / 2.0
# b, a = butter(FILTER_ORDER, [CUTOFF_LOW/nyq, CUTOFF_HIGH/nyq], btype='band')
# I_filtered = filtfilt(b, a, I_norm)
# Q_filtered = filtfilt(b, a, Q_norm)

# plt.figure()
# plt.subplot(1, 3, 1)
# step = max(1, len(I_filtered) // 5000)
# plt.scatter(I_filtered[::step], Q_filtered[::step], s=20, alpha=0.3, color = "red")
# plt.title("Созвездие. Полосовой фильтр")
# plt.xlabel("I")
# plt.ylabel("Q")
# plt.grid(True)
# plt.axis('equal')

# Частотная демодуляция
# analytic = I_filtered + 1j * Q_filtered
# phase = np.unwrap(np.angle(analytic))
# freq_demod = np.diff(phase)

# plt.subplot(1, 3, 2)
# limit = min(5000, len(freq_demod))
# plt.plot(freq_demod[:limit], linewidth=1, alpha=0.7)
# plt.title("Частота во времени (после демодуляции)")
# plt.xlabel("Отсчет")
# plt.ylabel("Частота (рад/отсчет)")
# plt.grid(True)

# Сглаживание
#freq_smooth = gaussian_filter1d(freq_demod, sigma=2.0)
#print(f"   Длина демодулированного сигнала: {len(freq_smooth)}")

# plt.subplot(1, 3, 3)
# plot_limit = min(5000, len(freq_smooth))
# plt.plot(freq_smooth[:plot_limit], linewidth=0.5, alpha=0.7, color = "red")
# plt.title("Частота во времени (сглаженная)")
# plt.xlabel("Отсчет")
# plt.ylabel("Частота")
# plt.grid(True)
# plt.tight_layout()
# plt.show()

print("ЭТАП 3: Биты")

#threshold = np.mean(demod_ds)
binary = signal_demod.astype(bool)

plt.figure()
plt.plot(binary[:200])
plt.title("Биты")
plt.grid()
plt.show()

print("ЭТАП 4: Корреляция")

binary_sig = 2 * binary.astype(float) - 1
preamble_sig = 2 * preamble_ref - 1
sync_sig = 2 * sync_ref - 1

len_data = len(binary_sig)

corr_pre = correlate(binary_sig, preamble_sig, mode='full')
corr_sync = correlate(binary_sig, sync_sig, mode='full')

lags_pre = np.arange(-(len(preamble_sig)-1), len(binary_sig))
lags_sync = np.arange(-(len(sync_sig)-1), len(binary_sig))

idx_preamble = np.where(corr_pre > MIN_CORR)[0]
idx_sync = np.where(corr_sync > MIN_CORR)[0]

positions_pre = []
for k in idx_preamble:
    lag = lags_pre[k]
    # Формула позиции: Lag + Length(Pattern)
    pos = lag + len(preamble_sig)

    if 1 <= pos <= len_data:
        positions_pre.append(pos)

positions_sync = []
for k in idx_sync:
    lag = lags_sync[k]
    pos = lag + len(sync_sig)

    if 1 <= pos <= len_data:
        positions_sync.append(pos)

# Графики корреляции
plt.figure()
plt.subplot(2, 1, 1)
plt.plot(lags_pre, corr_pre)
plt.title('Значения корреляции преамбулы')
plt.xlabel('Лаг')
plt.ylabel('Значения корреляции')
plt.axhline(y=MIN_CORR, color='r', linestyle='-', linewidth=3, label='Порог')
plt.xlim([0, 1550000])
plt.grid(True)
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(lags_sync, corr_sync)
plt.title('Значения корреляции синхрослова')
plt.xlabel('Лаг')
plt.ylabel('Значения корреляции')
plt.axhline(y=MIN_CORR, color='r', linestyle='-', linewidth=3, label='Порог')
plt.xlim([0, 1550000])
plt.grid(True)
plt.legend()

# Корреляционный поиск
# corr_pre = correlate(binary, PREAMBLE, mode='valid')
# corr_sync = correlate(binary, SYNC_BITS, mode='valid')
# pre_pos = np.where(corr_pre >= MIN_CORR)[0]
# sync_pos = np.where(corr_sync >= MIN_CORR)[0]

print(f"     Найдено ПРЕАМБУЛ: {len(positions_pre)}")
print(f"     Найдено СИНХРОСЛОВ: {len(positions_sync)}")

print("ЭТАП 5: Поиск пар")
pairs = []
num_pairs = 0
j_start = 0
for p_pos in positions_pre:
    found = False
    for s_pos in positions_sync[j_start:]:
        if s_pos > p_pos:
            dist = s_pos - p_pos
            if dist <= DISTANCE:
                num_pairs += 1
                pairs.append((p_pos, s_pos, dist))
                found = True
            elif dist > DISTANCE:
                break

    if found:
        pass

print(f" Найдено пар: {num_pairs}")

if num_pairs > 0:
        print("Первые 5 пар [Pos_Preamb, Pos_Sync, Dist]:")
        for p in pairs[:5]:
            print(p)

plt.show()

# Поиск пар PRE+SYNC
# pairs = []
# for p in pre_pos:
#     for s in sync_pos:
#         if 0 < (s - p) <= 64:
#             pairs.append((p, s))

# Убираем дубликаты
# clean_pairs = []
# last_p = -100
# for p, s in sorted(pairs):
#     if p - last_p > 20:
#         clean_pairs.append((p, s))
#         last_p = p


print("Обработка завершена")