% Generate 500 improved (X, Y) sinogram pairs for NN training v2.
%
% X = sinogram_blur  (improved Step1-like simulation)
% Y = sinogram_clean (Radon forward from mu phantom)
%
% Output: output/training_data_v2/phantom_001 ... phantom_500

clear;
addpath Step1_subroutines/

out_root = 'output/training_data_v2/';
if ~exist(out_root, 'dir')
    mkdir(out_root);
end

p = vhpt_default_params();
num_phantoms = 500;
grid_size = 128;

fprintf('Generating %d improved training phantoms -> %s\n', num_phantoms, out_root);
t_start = tic;

for idx = 1:num_phantoms
    phantom_dir = sprintf('%sphantom_%03d/', out_root, idx);
    if ~exist(phantom_dir, 'dir')
        mkdir(phantom_dir);
    end

    [mu, phantom_meta] = generate_phantom_mu(grid_size, idx);
    sinogram_clean = compute_clean_sinogram(mu, p.phi, p.t_pseudo);

    % Scale clean to physical-like amplitude (match real Step1 sinogram scale)
    amp = 5e-5 + 1.5e-4 * rand;
    sinogram_clean = amp * sinogram_clean / (max(abs(sinogram_clean(:))) + 1e-12);
    sinogram_blur = simulate_blur_sinogram(sinogram_clean);

    meta.min_input = min(sinogram_blur(:));
    meta.max_input = max(sinogram_blur(:));
    meta.min_target = min(sinogram_clean(:));
    meta.max_target = max(sinogram_clean(:));
    meta.phi = p.phi;
    meta.t_pseudo = p.t_pseudo;
    meta.params = p;
    meta.phantom = phantom_meta;
    meta.sim_version = 'v2';

    save([phantom_dir, 'sinogram_blur.mat'], 'sinogram_blur');
    save([phantom_dir, 'sinogram_clean.mat'], 'sinogram_clean');
    save([phantom_dir, 'meta.mat'], 'meta');
    save([phantom_dir, 'mu.mat'], 'mu');

    if mod(idx, 50) == 0 || idx == 1
        fprintf('  [%3d/%3d] saved phantom_%03d (%.1f s elapsed)\n', ...
            idx, num_phantoms, idx, toc(t_start));
    end
end

% Sanity check figure
load([out_root, 'phantom_001/sinogram_clean.mat']);
load([out_root, 'phantom_001/sinogram_blur.mat']);
load([out_root, 'phantom_001/mu.mat']);
mu_check = iradon(sinogram_clean, p.phi / (2 * pi) * 360);

fig = figure('Visible', 'off', 'Position', [100 100 1200 400]);
subplot(1, 4, 1); imagesc(mu); axis image off; title('mu');
subplot(1, 4, 2); imagesc(sinogram_blur); axis image off; title('blur X (v2)');
subplot(1, 4, 3); imagesc(sinogram_clean); axis image off; title('clean Y');
subplot(1, 4, 4); imagesc(flipud(mu_check)); axis image off; title('FBP(clean)');
saveas(fig, [out_root, 'sanity_check_v2.png']);
close(fig);

fprintf('Done in %.1f s. Data in %s\n', toc(t_start), out_root);
