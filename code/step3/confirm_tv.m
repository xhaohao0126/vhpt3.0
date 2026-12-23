function confirm_tv(mode)
% Synthetic projections already use image-row orientation and normalized mu.
root = fullfile('experiments','results','confirmation_v1');
addpath(fullfile('code','step3','Step3_subroutines'));
load(fullfile(root,'projection.mat'),'P','R','mu','clean','blur','maxerr');
PT = P.';
f = @(x) reshape(R*reshape(P*x,128,100),[],1);
g = @(y) PT*reshape(R.'*reshape(y,200,100),[],1);
rng(46);
x = rand(128^2,1);
y = rand(20000,1);
adjError = abs(dot(f(x),y)-dot(x,g(y)))/abs(dot(f(x),y));
assert(adjError<1e-10 && maxerr<1e-4);
for k=1:20
    x = g(f(x));
    x = x/norm(x);
end
scale = norm(f(x));
op.N = 128;
op.forward = @(x) f(x)/scale;
op.adjoint = @(y) g(y)/scale;
config = fullfile(root,'tv_config.mat');
if strcmp(mode,'calibrate')
    assert(~isfile(config));
    iters = 80;
    lambdas = [0.0001 0.0005 0.002 0.01];
    mse = zeros(size(lambdas));
    ref = double(mu);
    for j=1:numel(lambdas)
        tic
        m = double(blur);
        rec = tomo_tv(m/norm(m,'fro'),op,2,lambdas(j),iters,[]);
        mse(j) = mean((rescale(rec)-ref).^2,'all');
        fprintf('lambda %.6g MSE %.6g time %.2fs\n',lambdas(j),mse(j),toc);
    end
    [~,idx] = min(mse);
    lambda = lambdas(idx);
    m = double(clean);
    rec = tomo_tv(m/norm(m,'fro'),op,2,lambda,iters,[]);
    im = rescale(rec);
    orientation = [norm(im-ref,'fro'),norm(flipud(im)-ref,'fro'),norm(fliplr(im)-ref,'fro'),norm(im.'-ref,'fro')];
    assert(orientation(1)<min(orientation(2:end)));
    disp(orientation)
    save(config,'lambda','lambdas','mse','scale','iters','adjError','orientation','rec','ref','-v7');
    return
end
assert(strcmp(mode,'run'));
C = load(config);
assert(abs(scale-C.scale)<1e-7);
src = fullfile(root,'tv_inputs');
dest = fullfile(root,'tv_outputs');
if ~isfolder(dest), mkdir(dest); end
files = dir(fullfile(src,'*.mat'));
assert(numel(files)==20);
for k=1:numel(files)
    tic
    outfile = fullfile(dest,files(k).name);
    if isfile(outfile), continue; end
    load(fullfile(src,files(k).name),'deblurred_sinogram','labels');
    assert(isequal(size(deblurred_sinogram),[200 100 14]));
    reconstruction = zeros(128,128,14);
    residual = zeros(1,14);
    for j=1:14
        m = double(deblurred_sinogram(:,:,j));
        m = m / norm(m,'fro');
        u = tomo_tv(m,op,2,C.lambda,C.iters,[]);
        assert(all(isfinite(u(:))) && max(u(:))>min(u(:)));
        reconstruction(:,:,j) = u;
        residual(j) = norm(op.forward(u(:))-m(:));
    end
    save(outfile,'reconstruction','labels','residual','-v7');
    fprintf('%d %s %.2fs\n',k,files(k).name,toc);
end
end
