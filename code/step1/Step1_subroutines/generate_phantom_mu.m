function [mu, meta] = generate_phantom_mu(N, rng_seed)
%GENERATE_PHANTOM_MU Random Beltrami parameter mu on the unit disc.

if nargin < 1, N = 128; end
if nargin < 2, rng_seed = randi(1e9); end
rng(rng_seed);

[x, y] = meshgrid(linspace(-1, 1, N), linspace(-1, 1, N));
r = sqrt(x.^2 + y.^2);
disc = r <= 1;
mu = zeros(N, N);

% Mild background variation (small contrast EIT regime)
bg_level = 0.02 * (rand - 0.5);
mu(disc) = bg_level;

phantom_type = randi(4);
meta.phantom_type = phantom_type;

switch phantom_type
    case 1  % 1-3 elliptical inclusions
        num_inclusions = randi([1, 3]);
        meta.inclusions = struct([]);
        for k = 1:num_inclusions
            mu = add_inclusion(mu, x, y, disc, k, meta);
        end
    case 2  % ring + inclusion
        ring_r = 0.25 + 0.35 * rand;
        ring_w = 0.04 + 0.08 * rand;
        ring = abs(r - ring_r) <= ring_w & disc;
        mu(ring) = 0.2 + 0.5 * rand;
        meta.ring = [ring_r, ring_w];
        mu = add_inclusion(mu, x, y, disc, 1, meta);
    case 3  % two close inclusions (challenge case)
        cx = 0.15 * (rand - 0.5); cy = 0.15 * (rand - 0.5);
        for k = 1:2
            rx = 0.07 + 0.1 * rand; ry = rx * (0.7 + 0.6 * rand);
            incl = ((x - cx - 0.12 * (-1)^k).^2 / rx^2 + (y - cy).^2 / ry^2) <= 1;
            contrast = 0.25 + 0.45 * rand * (-1)^k;
            mu(incl & disc) = contrast;
        end
    case 4  % smooth blob (Gaussian mixture)
        num_blobs = randi([2, 4]);
        for k = 1:num_blobs
            cx = (rand - 0.5) * 1.2; cy = (rand - 0.5) * 1.2;
            sig = 0.08 + 0.15 * rand;
            blob = exp(-((x - cx).^2 + (y - cy).^2) / (2 * sig^2));
            mu = mu + (0.15 + 0.4 * rand) * blob .* disc;
        end
end

mu(~disc) = 0;
mu = max(min(mu, 0.85), -0.85);
meta.rng_seed = rng_seed;
meta.grid_size = N;
end

function mu = add_inclusion(mu, x, y, disc, k, meta)
cx = (rand - 0.5) * 1.2;
cy = (rand - 0.5) * 1.2;
rx = 0.07 + 0.2 * rand;
ry = 0.07 + 0.2 * rand;
angle = 2 * pi * rand;
xc = (x - cx) * cos(angle) + (y - cy) * sin(angle);
yc = -(x - cx) * sin(angle) + (y - cy) * cos(angle);
incl = ((xc / rx).^2 + (yc / ry).^2) <= 1;
contrast = 0.12 + 0.55 * rand;
if rand > 0.5, contrast = -contrast; end
mu(incl & disc) = contrast;
if isfield(meta, 'inclusions')
    meta.inclusions(k).center = [cx, cy];
    meta.inclusions(k).radii = [rx, ry];
    meta.inclusions(k).contrast = contrast;
end
end
