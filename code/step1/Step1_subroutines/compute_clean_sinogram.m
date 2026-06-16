function sinogram_clean = compute_clean_sinogram(mu, phi, t_pseudo)
%COMPUTE_CLEAN_SINOGram First-order odd sinogram from known mu phantom.

if nargin < 2
    p = vhpt_default_params();
    phi = p.phi;
    t_pseudo = p.t_pseudo;
end

angles_deg = phi / (2 * pi) * 360;
[R, xp] = radon(mu, angles_deg);

sinogram_clean = zeros(numel(t_pseudo), numel(phi));
for j = 1:numel(phi)
    sinogram_clean(:, j) = interp1(xp, R(:, j), t_pseudo, 'linear', 0);
end
sinogram_clean = flipud(sinogram_clean);
end
