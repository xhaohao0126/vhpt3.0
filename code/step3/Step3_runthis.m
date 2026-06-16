%===================================================================================================
%===================================================================================================
% Generate comparison figures for baseline vs new-model deblurred sinograms
% and run Step3 TV inversion on each target.
%
% For each target, this script saves a 4-panel figure:
%   1) initial sinogram
%   2) baseline deblurred sinogram
%   3) new-model deblurred sinogram
%   4) Step3 TV reconstruction
%
% It also saves per-model Step3 outputs for traceability.
%
% Copyright (c) 2024 Samuli Siltanen, Siiri Rautio
% Date last modified: June 2024
%===================================================================================================
%===================================================================================================

clear all;
close all;

addpath Step3_subroutines/

paths = Step3_paths();
outdir = paths.outdir;
if ~exist(outdir, 'dir')
    mkdir(outdir)
end

target_outdir = fullfile(outdir, paths.comparison_subdir);
if ~exist(target_outdir, 'dir')
    mkdir(target_outdir)
end

load RadonMatrix A measang N P Nang
normA = normest(A);
A = A / normA;

targets = paths.targets;
baseline_dir = paths.baseline_dir;
newmodel_dir = paths.newmodel_dir;
initial_dir = paths.initial_dir;
alpha_list = paths.alpha_list;
best_alpha = paths.best_alpha;
max_iter = paths.max_iter;
zero_pad_rows = paths.zero_pad_rows;
figure_resolution = paths.figure_resolution;
figure_size = paths.figure_size;
filename_suffix = paths.filename_suffix;
initial_suffix = paths.initial_suffix;

for t = 1:numel(targets)
    target = targets{t};
    filename = [target, filename_suffix];
    baseline_mat = fullfile(baseline_dir, [filename, '.mat']);
    newmodel_mat = fullfile(newmodel_dir, [filename, '.mat']);

    if ~exist(baseline_mat, 'file')
        warning('Missing baseline input file: %s', baseline_mat);
        continue;
    end
    if ~exist(newmodel_mat, 'file')
        warning('Missing new-model input file: %s', newmodel_mat);
        continue;
    end

    S_base = load(baseline_mat);
    S_new = load(newmodel_mat);
    sinogram_base = double(S_base.deblurred_sinogram);
    sinogram_new = double(S_new.deblurred_sinogram);

    initial_mat = fullfile(initial_dir, [target, initial_suffix, '.mat']);
    if ~exist(initial_mat, 'file')
        warning('Missing initial sinogram input file: %s', initial_mat);
        continue;
    end

    S_init = load(initial_mat);
    sinogram_init = double(S_init.sinogram);

    mn_base = [sinogram_base; zeros(1, zero_pad_rows)];
    m_base = mn_base / normA;
    m_base = m_base / norm(m_base);

    mn_new = [sinogram_new; zeros(1, zero_pad_rows)];
    m_new = mn_new / normA;
    m_new = m_new / norm(m_new);

    % Run Step3 TV inversion on the new-model sinogram.
    recn_best = [];
    for a = 1:numel(alpha_list)
        alpha = alpha_list(a);
        recn = tomo_tv(m_new, A, 2, alpha, max_iter, 1);
        recn = flipud(recn);
        recn_cond = (1 - recn) ./ (1 + recn);

        if abs(alpha - best_alpha) < 1e-12
            recn_best = recn_cond;
        end
    end

    if isempty(recn_best)
        error('Failed to compute Step3 TV reconstruction for %s', target);
    end

    % Save individual output artifacts.
    base_png = fullfile(target_outdir, [filename, '_baseline.png']);
    new_png = fullfile(target_outdir, [filename, '_newmodel.png']);
    step3_png = fullfile(target_outdir, [filename, '_step3_tv.png']);
    imwrite(uint8(rescale(sinogram_base, 1, 256)), base_png);
    imwrite(uint8(rescale(sinogram_new, 1, 256)), new_png);
    imwrite(uint8(rescale(recn_best, 1, 256)), step3_png);

    step3_mat = fullfile(target_outdir, [filename, '_step3_tv.mat']);
    save(step3_mat, 'recn_best');

    % Create the requested four-panel comparison figure.
    fig = figure('Visible', 'off');
    set(fig, 'Position', figure_size);
    tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    imagesc(sinogram_init);
    title([target, ': initial sinogram']);
    colormap gray; axis off; axis image;

    nexttile;
    imagesc(sinogram_base);
    title([target, ': baseline deblurred sinogram']);
    colormap gray; axis off; axis image;

    nexttile;
    imagesc(sinogram_new);
    title([target, ': new-model deblurred sinogram']);
    colormap gray; axis off; axis image;

    nexttile;
    imagesc(reshape(recn_best, [N, N]));
    title([target, ': Step3 TV reconstruction']);
    colormap gray; axis off; axis image;

    exportgraphics(fig, fullfile(target_outdir, [filename, '_quad_comparison.png']), 'Resolution', figure_resolution);
    close(fig)
end




