function sinogram_blur = simulate_blur_sinogram(sinogram_clean, params)
%SIMULATE_BLUR_SINOGRAM Improved Step1-like blurry sinogram (v2 physics).
%
% Input sinogram_clean should already be at target physical amplitude.
% Output has the same value scale as input (degraded, not re-scaled).

if nargin < 2, params = struct(); end

s = sinogram_clean;
Nt = size(s, 1);
Nang = size(s, 2);
amp = max(abs(s(:))) + 1e-12;

% --- 1) Anisotropic Gaussian blur ---
sig_t = 1.5 + 4 * rand;
sig_a = 0.3 + 1.2 * rand;
kt = max(3, 2 * ceil(3 * sig_t) + 1);
ka = max(3, 2 * ceil(3 * sig_a) + 1);
ht = exp(-0.5 * ((-floor(kt/2):floor(kt/2))' / sig_t).^2);
ha = exp(-0.5 * ((-floor(ka/2):floor(ka/2)) / sig_a).^2);
ht = ht / sum(ht);
ha = ha / sum(ha);
s = conv2(s, ht * ha, 'same');

% --- 2) Windowed spectral truncation along pseudo-time ---
ee = 0.03 + 0.04 * rand;
tauMAX = 4 + 4 * rand;
a_win = -log(ee) / tauMAX^2;
S = fft(s, [], 1);
freq = (0:Nt-1)' / Nt;
freq(freq > 0.5) = freq(freq > 0.5) - 1;
omega = 2 * pi * freq * (Nt / 6);
win = exp(-a_win * omega.^2);
S = S .* win;
s = real(ifft(S, [], 1));

% --- 3) Integration smear ---
n_int = randi([2, 5]);
for k = 1:n_int
    kernel = ones(3 + 2 * randi(4), 1);
    kernel = kernel / sum(kernel);
    s = conv2(s, kernel, 'same');
end

% --- 4) Higher-order scattering contamination ---
ho_strength = amp * (0.5 + 2.5 * rand);
t_axis = (0:Nt-1)' / max(Nt - 1, 1);
for j = 1:Nang
    f1 = 1 + 6 * rand;
    f2 = 1 + 6 * rand;
    p1 = 2 * pi * rand;
    p2 = 2 * pi * rand;
    col = ho_strength * (sin(2 * pi * f1 * t_axis + p1) ...
        + 0.5 * sin(2 * pi * f2 * t_axis + p2));
    s(:, j) = s(:, j) + col * (0.3 + rand);
end

% --- 5) Low-rank cross-angle coupling ---
rank = randi([2, 5]);
U = randn(Nt, rank);
V = randn(Nang, rank);
s = s + ho_strength * 0.3 * (U * V') / sqrt(rank);

% --- 6) Additive noise ---
noise_level = amp * (0.02 + 0.12 * rand);
s = s + noise_level * randn(size(s));

% --- 7) Edge taper artifacts ---
edge_w = max(2, round(0.02 * Nt));
taper = ones(Nt, 1);
taper(1:edge_w) = linspace(0.6, 1, edge_w)';
taper(end-edge_w+1:end) = linspace(1, 0.6, edge_w)';
s = s .* taper;

sinogram_blur = s;
end
