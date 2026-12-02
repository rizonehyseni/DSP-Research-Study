function y = filter_lowpass(x, fs, strength)
% FILTER_LOWPASS  Cuts frequencies above the cutoff (strength = cutoff in Hz: 7000, 5000, 3000).

% 1. Zero-phase Butterworth low-pass filter
[z, p, k] = butter(8, strength / (fs / 2));
sos = zp2sos(z, p, k);
y = filtfilt(sos, 1, x);

% 2. Keep these two lines
y = y(1:length(x));        % same length as the input
y = min(max(y, -1), 1);    % values between -1 and 1
end