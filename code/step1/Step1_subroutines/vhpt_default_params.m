function p = vhpt_default_params()
%VHPT_DEFAULT_PARAMS Shared Step1 / training-data parameters.
p.tauMAX      = 6;
p.Ntau_half   = 20;
p.Nang        = 100;
p.ee          = 0.05;
p.t_pseudoMAX = 3;
p.Nt_pseudo   = 256;
p.Nth         = 128;
p.phi         = (0:(p.Nang-1))/(p.Nang-1)*2*pi;
p.t_pseudo    = linspace(-p.t_pseudoMAX, p.t_pseudoMAX, p.Nt_pseudo);
end
