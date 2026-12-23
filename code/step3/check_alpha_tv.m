function check_alpha_tv(which)
if nargin==0, which='check'; end
assert(strcmp(which,'selected') || strcmp(which,'check'));
% Check matched single-example inputs against double-precision MATLAB tomo_tv.
addpath(fullfile('code','step3','Step3_subroutines'));
base = fullfile('experiments','results');
root = fullfile(base,'confirmation_v1');
out = fullfile(base,'alpha_val_v1');
load(fullfile(root,'projection.mat'),'P','R');
load(fullfile(root,'tv_config.mat'),'scale','lambda');
assert(abs(lambda-1e-4)<1e-12);
load(fullfile(out,[which '.mat']),'gpu','sino','mu','labels');
PT = P.';
op.N = 128;
op.forward = @(x) reshape(R*reshape(P*x,128,100),[],1)/scale;
op.adjoint = @(y) PT*reshape(R.'*reshape(y,200,100),[],1)/scale;
recon = zeros(size(gpu));
rel = zeros(size(sino,1),1);
for i=1:size(sino,1)
    m = double(squeeze(sino(i,:,:)));
    u = tomo_tv(m/norm(m,'fro'),op,2,lambda,320,[]);
    recon(i,:,:) = u;
    rel(i)=norm(u-double(squeeze(gpu(i,:,:))),'fro')/norm(u,'fro');
    assert(rel(i)<1e-4);
    fprintf('%d  relative error %.4g\n',i,rel(i));
end
save(fullfile(out,['matlab_' which '.mat']),'rel','recon','labels','mu','-v7');
end
