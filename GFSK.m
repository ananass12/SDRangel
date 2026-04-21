clear; clc; close all;

%% параметры
cutoff_low = 500;
cutoff_high = 15000;
sps = 4;
SYNC_WORD = 0x930B51DE;
PREAMBLE_HEX = 0xAAAAAAAA;
min_corr =  40;
distance = 32;
bitrate = 9600;

PREAMBLE = int2bit(PREAMBLE_HEX, 32); 
SYNC_BITS = int2bit(SYNC_WORD, 32);

PREAMBLE = repelem(PREAMBLE, sps);
SYNC_BITS = repelem(SYNC_BITS, sps);

%% загрузка данных
fprintf('Начало работы...\n');

[data_raw, fs] = audioread('22-11-33_465996kHz.wav');

figure;
plot(data_raw);
title('WAV сигнал');
xlabel('Сэмплы');
ylabel('Амплитуда');
grid on;

I_raw = data_raw(:,1); 
Q_raw = data_raw(:,2);

%% нормировка
I_norm = 2 * (I_raw - min(I_raw))/(max(I_raw) - min(I_raw)) - 1;
Q_norm = 2 * (Q_raw - min(Q_raw))/(max(Q_raw) - min(Q_raw)) - 1;

%printf('I диапазон');

figure;
subplot(2, 1, 1);
scatter(I_raw, Q_raw, 'filled');
title('Созвездие сырое');
xlabel('I');
ylabel('Q');
grid on;

subplot(2, 1, 2);
scatter(I_norm, Q_norm, 'filled');
title('Созвездие нормализованное');
xlabel('I');
ylabel('Q');
grid on;

complex_signal = I_norm + 1j * Q_norm;
complex_signal = complex_signal(:);

%% GFSK
fprintf('GFSK демодуляция...\n');

%gfskMod = comm.CPMModulator('ModulationOrder', 2, 'FrequencyPulse', 'Gaussian', 'BandwidthTimeProduct', 0.5, 'ModulationIndex', 1, 'BitInput', true);
gfskDemod = comm.CPMDemodulator('ModulationOrder', 16, 'FrequencyPulse', 'Gaussian', ... 
               'BandwidthTimeProduct', 0.5, 'ModulationIndex', 1, ...
               'BitOutput', true, 'SamplesPerSymbol', sps);

signal_demod = gfskDemod(complex_signal);

figure;
plot(signal_demod);
title('Сигнал после GFSK демодуляции');
xlabel('Биты');
ylabel('Амплитуда');
grid on;

%% биты

binary = signal_demod > 0.5; 

figure;
plot(binary);
title('Биты');
xlabel('Бит');
ylabel('Значение');
grid on;

%% корреляция

% 0 - -1,  1 - 1.
binary_sig = 2 * double(binary) - 1;
preamble_sig = 2 * double(PREAMBLE) - 1;
sync_sig = 2 * double(SYNC_BITS) - 1;

len_data = length(binary_sig);

fprintf('Расчет корреляции...\n');

[corr_pre, lags_pre] = xcorr(binary_sig, preamble_sig, 'none');
[corr_sync, lags_sync] = xcorr(binary_sig, sync_sig, 'none');

idx_preamble = find(corr_pre > min_corr);
idx_sync = find(corr_sync > min_corr);

positions_pre = [];
for k = 1:length(idx_preamble)
    lag = lags_pre(idx_preamble(k));
    pos = lag + length(PREAMBLE);
    
    if pos >= 1 && pos <= length(binary)
        positions_pre = [positions_pre; pos];
    end
end

positions_sync = [];
for k = 1:length(idx_sync)
    lag = lags_sync(idx_sync(k));
    pos = lag + length(SYNC_BITS);
    
    if pos >= 1 && pos <= length(binary)
        positions_sync = [positions_sync; pos];
    end
end


figure;
subplot(2, 1, 1);
plot(lags_pre, corr_pre);
title('Значения корреляции преамбулы');
xlabel('Лаг'); 
ylabel('Значения корреляции'); 
yline(min_corr, 'r-', 'Порог','LineWidth', 3);
xlim([0, 1550000])
grid on;

subplot(2, 1, 2);
plot(lags_sync, corr_sync);
title('Значения корреляции синхрослова');
xlabel('Лаг'); 
ylabel('Значения корреляции');
yline(min_corr, 'r-', 'Порог','LineWidth', 3);
xlim([0, 1550000])
grid on;

fprintf('     Найденно ПРЕАМБУЛ: %d\n', length(positions_pre));
fprintf('     Найденно СИНХРОСЛОВ: %d\n', length(positions_sync));

fprintf('Поиск пар...\n');
pairs = [];
num_pairs = 0;

for i = 1:length(positions_pre)
    p_pos = positions_pre(i);
    
    for j = 1:length(positions_sync)
        s_pos = positions_sync(j);
        
        if s_pos > p_pos
            dist = s_pos - p_pos;
            
            if dist <= distance
                num_pairs = num_pairs + 1;
                pairs = [pairs; p_pos, s_pos, dist];
                break;
            end
        end
    end
end

fprintf('     Найденно ПАР: %d\n', num_pairs);

fprintf('Найденные пары: \n');
if ~isempty(pairs)
    for k = 1:size(pairs, 1)
        fprintf('  Пара %d: преамбула: %d, синхра: %d, расстояние: %d\n', k, pairs(k, 1), pairs(k, 2), pairs(k, 3));
        if pairs(k,3) == 32
            fprintf('   ИДЕАЛЬНАЯ ПАРА');
        end
    end
end