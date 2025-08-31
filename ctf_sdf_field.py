import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# TensoSDF ################################


# Positional encoding embedding. Code was taken from https://github.com/bmild/nerf.
class Embedder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.create_embedding_fn()

    def create_embedding_fn(self):
        embed_fns = []
        d = self.kwargs["input_dims"]
        out_dim = 0
        if self.kwargs["include_input"]:
            embed_fns.append(lambda x: x)
            out_dim += d

        max_freq = self.kwargs["max_freq_log2"]
        N_freqs = self.kwargs["num_freqs"]

        if self.kwargs["log_sampling"]:
            freq_bands = 2.0 ** torch.linspace(0.0, max_freq, N_freqs)
        else:
            freq_bands = torch.linspace(2.0**0.0, 2.0**max_freq, N_freqs)

        for freq in freq_bands:
            for p_fn in self.kwargs["periodic_fns"]:
                embed_fns.append(lambda x, p_fn=p_fn, freq=freq: p_fn(x * freq))
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    def embed(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)


def get_embedder(multires, input_dims=3):
    embed_kwargs = {
        "include_input": True,
        "input_dims": input_dims,
        "max_freq_log2": multires - 1,
        "num_freqs": multires,
        "log_sampling": True,
        "periodic_fns": [torch.sin, torch.cos],
    }

    embedder_obj = Embedder(**embed_kwargs)

    def embed(x, eo=embedder_obj):
        return eo.embed(x)

    return embed, embedder_obj.out_dim


def contraction(xyz_sampled, aabb):
    return (xyz_sampled - aabb[0]) / (aabb[1] - aabb[0])


def gaussian_kernel2D(kernel_size=5, sigma=1.0):
    x = torch.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
    y = torch.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
    xx, yy = torch.meshgrid(x, y)
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel[None, None, ...] / kernel.sum()
    return kernel


def gaussian_kernel1D(kernel_size=5, sigma=1.0):
    x = torch.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    kernel = kernel[None, None, ...] / kernel.sum()
    return kernel


class GaussianBlur2D(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0, stride=2, device="cuda"):
        super(GaussianBlur2D, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.stride = stride
        self.register_buffer("kernel", gaussian_kernel2D(kernel_size, sigma).to(device))

    def forward(self, x):
        return F.conv2d(
            x, self.kernel, stride=self.stride, padding=self.kernel_size // 2
        )


class GaussianBlur1D(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0, stride=2, device="cuda"):
        super(GaussianBlur1D, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.stride = stride
        self.register_buffer("kernel", gaussian_kernel1D(kernel_size, sigma).to(device))

    def forward(self, x):
        return F.conv1d(
            x, self.kernel, stride=self.stride, padding=self.kernel_size // 2
        )


# FourieRF ################################


def N_to_reso(n_voxels, bbox):
    xyz_min, xyz_max = bbox
    dim = len(xyz_min)
    voxel_size = ((xyz_max - xyz_min).prod() / n_voxels).pow(1 / dim)
    return ((xyz_max - xyz_min) / voxel_size).long()


def map_to_visualize(x):
    return 0.5 + np.arctan(x) / np.pi


def fourier_on_lines(lines, frequency_cap):
    assert (frequency_cap >= 0).all()
    assert (frequency_cap <= 1).all()
    fourier_capped_lines = []
    for idx in range(len(lines)):
        # Cap lines
        fourier_line = torch.fft.rfft(lines[idx], dim=-2)
        padded_line = torch.zeros_like(fourier_line)

        resolution_line = fourier_line.shape[2]
        line_frequency_cap_continous = resolution_line * frequency_cap[idx]
        if line_frequency_cap_continous < 1:
            line_frequency_cap = 1
            padded_line[:, :, :line_frequency_cap, :] = fourier_line[
                :, :, :line_frequency_cap, :
            ]
        elif line_frequency_cap_continous >= resolution_line:
            padded_line[...] = fourier_line[...]
        else:
            line_frequency_cap = int(line_frequency_cap_continous)
            reminder_frequency = line_frequency_cap_continous - line_frequency_cap
            padded_line[:, :, :line_frequency_cap, :] = fourier_line[
                :, :, :line_frequency_cap, :
            ]
            # adding remainder
            padded_line[:, :, line_frequency_cap, :] = (
                reminder_frequency * fourier_line[:, :, line_frequency_cap, :]
            )

        line_capped = torch.fft.irfft(padded_line, dim=-2, n=lines[idx].shape[-2])
        # Store them
        fourier_capped_lines.append(line_capped)

    return fourier_capped_lines


def create_circle_array(n, m, r_ratio):
    """
    Create an nxm array with a circle of radius r marked with 1.0 inside and 0.0 outside.

    Parameters:
    n (int): Number of rows.
    m (int): Number of columns.
    r_ratio (float): Ratio of the radius of the circle to the smaller dimension of the array.

    Returns:
    numpy.ndarray: The resulting array.
    """
    # Calculate the radius
    square_side = max(n, m)
    diag = np.sqrt(2 * square_side**2)
    # radius = np.sqrt(r_ratio/2 * diag)
    radius = r_ratio / 2 * diag
    # Create an nxm array of zeros
    if r_ratio >= 1.0:
        array = np.ones((n, m))
        return torch.from_numpy(array).float() + 1e-6
    array = np.zeros((n, m))

    center_x, center_y = m // 2, n // 2

    # Create a coordinate grid
    y, x = np.ogrid[:n, :m]

    # Calculate the distance of each point from the center
    distance_from_center = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

    # Set the values within the radius to 1.0
    array[distance_from_center <= radius] = 1.0

    return torch.from_numpy(array).float() + 1e-6


def fourier_on_planes(planes, filters: list):
    fourier_capped_planes = []
    for idx in range(len(planes)):
        # Cap Planes
        fourier_plane = torch.fft.fft2(
            planes[idx]
        )  # rfft2 applies the fourier transform to the last 2 dimensions
        fourier_plane_shiffted = torch.fft.fftshift(fourier_plane)
        _, feat_dim, _, _ = fourier_plane_shiffted.shape

        filter_kernel = filters[idx].repeat(feat_dim, 1, 1).unsqueeze(0)
        fourier_plane_unshiffted = torch.fft.ifftshift(
            fourier_plane_shiffted * filter_kernel.to(fourier_plane_shiffted.device)
        )
        plane_capped = torch.real(torch.fft.ifft2(fourier_plane_unshiffted))

        fourier_capped_planes.append(plane_capped)

    return fourier_capped_planes


class FourierTensorVMSplit(nn.Module):
    def __init__(
        self,
        aabb,
        gridSize,
        device="cuda",
        sdf_n_comp=36,
        sdf_dim=256,
        init_n_levels=3,
        max_freq=1.0,
        sdf_clip=1.0,
    ):
        super().__init__()
        self.sdf_n_comp = sdf_n_comp
        self.sdf_dim = sdf_dim
        self.device = device

        self.matMode = [[0, 1], [0, 2], [1, 2]]
        self.vecMode = [2, 1, 0]
        self.comp_w = [1, 1, 1]
        self.nplane = len(self.vecMode)
        self.init_radius = 0.5

        self.kernel_size = 5
        self.sigma = 0.5
        self.define_gaussian(self.kernel_size, self.sigma)

        self.update_gridSize_aabb(gridSize, aabb, init_n_levels)

        self.init_svd_volume(device)
        self.init_mlp(device, sdf_multires=6, sdf_feat_multires=0)

        self.max_freq = max_freq
        # Fourier Frequency Handler
        self.sdf_clip = sdf_clip
        assert 0 < self.sdf_clip <= 1.0

        self.register_buffer(
            "frequency_cap_sdf",
            torch.tensor([self.sdf_clip, self.sdf_clip, self.sdf_clip]),
        )

        for i, size in enumerate(gridSize):
            mat_id_0, mat_id_1 = self.matMode[i]
            gaussian_blur = create_circle_array(
                gridSize.tolist()[mat_id_1],
                gridSize.tolist()[mat_id_0],
                r_ratio=self.sdf_clip,
            )
            self.register_buffer(f"filtering_kernel_{self.vecMode[i]}", gaussian_blur)

    def define_gaussian(self, kernel_size=5, sigma=0.8, stride=1):
        print(f"Gaussian settings: {kernel_size}, {sigma}")
        self.gaussian1d = GaussianBlur1D(
            kernel_size=kernel_size, sigma=sigma, stride=stride
        )

        self.gaussian2d = GaussianBlur2D(
            kernel_size=kernel_size, sigma=sigma, stride=stride
        )

    def update_gridSize_aabb(self, gridSize, aabb, n_levels):
        self.gridSize = gridSize
        self.aabb = aabb
        self.aabbSize = self.aabb[1] - self.aabb[0]
        self.units = self.aabbSize / (self.gridSize - 1)
        self.n_levels = n_levels
        print(f"current levels : {self.n_levels}, current units : {self.units}")

    def init_svd_volume(self, device):
        self.sdf_plane, self.sdf_line = self.circle_init_one_svd(
            self.sdf_n_comp, device
        )

    def init_mlp(self, device, sdf_multires, sdf_feat_multires=0):
        self.embed_fn = None
        sdf_input_ch = 3
        if sdf_multires > 0:
            self.embed_fn, sdf_pe_ch = get_embedder(
                sdf_multires, input_dims=sdf_input_ch
            )

        self.sdf_feat_embed_fn = None
        sdf_feat_input_ch = self.sdf_n_comp * self.nplane
        if sdf_feat_multires > 0:
            self.sdf_feat_embed_fn, sdf_feat_input_ch = get_embedder(
                sdf_feat_multires, input_dims=sdf_feat_input_ch
            )

        self.sdf_mat = nn.Sequential(
            nn.Linear(sdf_input_ch + sdf_pe_ch + sdf_feat_input_ch, self.sdf_dim),
            nn.Softplus(beta=100),
            nn.Linear(self.sdf_dim, self.sdf_dim),
            nn.Softplus(beta=100),
            nn.Linear(self.sdf_dim, 1),
        ).to(device)

        torch.nn.init.constant_(self.sdf_mat[0].bias, 0.0)
        torch.nn.init.constant_(self.sdf_mat[0].weight[:, 3:], 0.0)
        torch.nn.init.normal_(
            self.sdf_mat[0].weight[:, :3], 0.0, np.sqrt(2) / np.sqrt(self.sdf_dim)
        )
        torch.nn.init.constant_(self.sdf_mat[2].bias, 0.0)
        torch.nn.init.normal_(
            self.sdf_mat[2].weight, 0.0, np.sqrt(2) / np.sqrt(self.sdf_dim)
        )
        torch.nn.init.constant_(self.sdf_mat[4].bias, -self.init_radius)
        torch.nn.init.normal_(
            self.sdf_mat[4].weight, np.sqrt(np.pi) / np.sqrt(self.sdf_dim), 0.0001
        )

        self.sdf_mat[0] = nn.utils.weight_norm(self.sdf_mat[0])
        self.sdf_mat[2] = nn.utils.weight_norm(self.sdf_mat[2])
        self.sdf_mat[4] = nn.utils.weight_norm(self.sdf_mat[4])

    def circle_init_one_svd(self, n_component, device):
        plane_coef, line_coef = [], []
        for i in range(self.nplane):
            planeSize = self.gridSize[self.matMode[i]]
            lineSize = self.gridSize[self.vecMode[i]]
            init_plane = (
                self.circle_init(planeSize)
                .expand(n_component, planeSize[0], planeSize[1])
                .unsqueeze(0)
            )  # 1, n, grid, grid
            init_line = torch.ones((1, n_component, lineSize, 1)) * (
                1.0 / (n_component * self.nplane)
            )  # 1, n, grid, 1
            plane_coef.append(nn.Parameter(init_plane.clone()))
            line_coef.append(nn.Parameter(init_line.clone()))

        return nn.ParameterList(plane_coef).to(device), nn.ParameterList(line_coef).to(
            device
        )

    def circle_init(self, gridSize):
        x = torch.linspace(-1, 1, gridSize[0])
        y = torch.linspace(-1, 1, gridSize[1])
        x, y = torch.meshgrid(x, y)
        pts = torch.stack([x, y], dim=-1)
        init_sdf = (
            torch.linalg.norm(pts, ord=2, dim=-1, keepdim=True) - self.init_radius
        )
        return init_sdf.permute(2, 0, 1)  # (1, grid_sz, grid_sz)

    @torch.no_grad()
    def increase_frequency_cap(self, max_number_of_iterations):
        if (self.frequency_cap_sdf >= self.max_freq).all():
            return
        delta_sdf = (self.max_freq - self.sdf_clip) / max_number_of_iterations

        self.frequency_cap_sdf = torch.clamp(
            self.frequency_cap_sdf + delta_sdf, 0, self.max_freq
        )

        self.update_filters()

    def percentage_of_parameters(self):
        gaussian_blur = getattr(self, f"filtering_kernel_{self.vecMode[0]}").clone()
        mask = gaussian_blur >= 0.5
        return mask.sum() / (gaussian_blur.shape[0] * gaussian_blur.shape[1])

    def fourier_cap(self):
        """
        This function smooths the signals encoded in the the TensoRF representation. It should be called once at the start of every iteration as
        long frequency_cap < 100.
        """

        filter_kernel_list = [
            getattr(self, f"filtering_kernel_{self.vecMode[idx]}")
            for idx in range(len(self.vecMode))
        ]

        self.sdf_line_capped = fourier_on_lines(self.sdf_line, self.frequency_cap_sdf)
        self.sdf_planes_capped = fourier_on_planes(self.sdf_plane, filter_kernel_list)

    def compute_sdf_feature(self, xyz_sampled):
        # plane + line basis
        coordinate_plane = (
            torch.stack(
                (
                    xyz_sampled[..., self.matMode[0]],
                    xyz_sampled[..., self.matMode[1]],
                    xyz_sampled[..., self.matMode[2]],
                )
            )
            .detach()
            .view(3, -1, 1, 2)
        )
        coordinate_line = torch.stack(
            (
                xyz_sampled[..., self.vecMode[0]],
                xyz_sampled[..., self.vecMode[1]],
                xyz_sampled[..., self.vecMode[2]],
            )
        )
        coordinate_line = (
            torch.stack((torch.zeros_like(coordinate_line), coordinate_line), dim=-1)
            .detach()
            .view(3, -1, 1, 2)
        )

        plane_coef_point, line_coef_point = [], []
        for idx_plane in range(len(self.sdf_planes_capped)):
            plane_coef_point.append(
                F.grid_sample(
                    self.sdf_planes_capped[idx_plane],
                    coordinate_plane[[idx_plane]],
                    align_corners=True,
                ).view(-1, *xyz_sampled.shape[:1])
            )
            line_coef_point.append(
                F.grid_sample(
                    self.sdf_line_capped[idx_plane],
                    coordinate_line[[idx_plane]],
                    align_corners=True,
                ).view(-1, *xyz_sampled.shape[:1])
            )
        plane_coef_point, line_coef_point = torch.cat(plane_coef_point), torch.cat(
            line_coef_point
        )

        return plane_coef_point * line_coef_point

    def TV_loss_sdf(self, reg):
        total = 0
        for idx in range(len(self.sdf_planes_capped)):
            total = (
                total + reg(self.sdf_planes_capped[idx]) * 1e-2
            )  # + reg(self.sdf_line[idx]) * 1e-3
        return total

    def update_filters(self):
        for i, size in enumerate(self.gridSize):
            mat_id_0, mat_id_1 = self.matMode[i]

            filter_kernel = create_circle_array(
                self.gridSize[mat_id_1].item(),
                self.gridSize[mat_id_0].item(),
                r_ratio=self.frequency_cap_sdf[i].item(),
            ).to(self.gridSize.device)
            setattr(self, f"filtering_kernel_{self.vecMode[i]}", filter_kernel)

    @torch.no_grad()
    def up_sampling_Fourier_VM(
        self, plane_coef, line_coef, res_target, plane_capped, line_capped
    ):

        for i in range(len(self.vecMode)):
            vec_id = self.vecMode[i]
            mat_id_0, mat_id_1 = self.matMode[i]
            plane_coef[i] = nn.Parameter(
                F.interpolate(
                    plane_capped[i].data,
                    size=(res_target[mat_id_1], res_target[mat_id_0]),
                    mode="bilinear",
                    align_corners=True,
                )
            )
            line_coef[i] = nn.Parameter(
                F.interpolate(
                    line_capped[i].data,
                    size=(res_target[vec_id], 1),
                    mode="bilinear",
                    align_corners=True,
                )
            )

        return plane_coef, line_coef

    @torch.no_grad()
    def upsample_volume_grid(self, res_target):
        self.fourier_cap()
        new_levels = self.n_levels + 1
        res_target = (res_target / 2 ** (new_levels - 1)).int() * 2 ** (
            new_levels - 1
        )  # can be divided by new_levels - 1

        self.sdf_plane, self.sdf_line = self.up_sampling_Fourier_VM(
            self.sdf_plane,
            self.sdf_line,
            res_target,
            self.sdf_planes_capped,
            self.sdf_line_capped,
        )

        self.update_gridSize_aabb(res_target, self.aabb, new_levels)
        print(f"upsamping to {res_target}")

    @torch.no_grad()
    def shrink(self, new_aabb):
        self.fourier_cap()
        print("Old grid size", self.gridSize)
        print("====> shrinking ...")
        xyz_min, xyz_max = new_aabb
        t_l, b_r = (xyz_min - self.aabb[0]) / self.units, (
            xyz_max - self.aabb[0]
        ) / self.units
        # print(new_aabb, self.aabb)
        # print(t_l, b_r,self.alphaMask.alpha_volume.shape)
        t_l, b_r = torch.round(torch.round(t_l)).long(), torch.round(b_r).long() + 1
        b_r = torch.stack([b_r, self.gridSize]).amin(0)
        # print(self.app_plane[0].grad)
        for i in range(len(self.vecMode)):
            mode0 = self.vecMode[i]
            self.sdf_line[i] = torch.nn.Parameter(
                self.sdf_line[i].data[..., t_l[mode0] : b_r[mode0], :]
            )
            mode0, mode1 = self.matMode[i]
            self.sdf_plane[i] = torch.nn.Parameter(
                self.sdf_plane[i].data[
                    ..., t_l[mode1] : b_r[mode1], t_l[mode0] : b_r[mode0]
                ]
            )

        newSize = b_r - t_l
        # self.aabb = new_aabb
        self.update_gridSize_aabb((newSize[0], newSize[1], newSize[2]), new_aabb)

    def gradient(self, x, training=False, sdf=None):
        eps = self.units
        # 1st-order gradient
        eps_x = torch.tensor([eps[0], 0.0, 0.0], dtype=x.dtype, device=x.device)  # [3]
        eps_y = torch.tensor([0.0, eps[1], 0.0], dtype=x.dtype, device=x.device)  # [3]
        eps_z = torch.tensor([0.0, 0.0, eps[2]], dtype=x.dtype, device=x.device)  # [3]
        sdf_x_pos = self.forward(x + eps_x)
        sdf_x_neg = self.forward(x - eps_x)
        sdf_y_pos = self.forward(x + eps_y)
        sdf_y_neg = self.forward(x - eps_y)
        sdf_z_pos = self.forward(x + eps_z)
        sdf_z_neg = self.forward(x - eps_z)
        gradient_x = (sdf_x_pos - sdf_x_neg) / (2 * eps[0])
        gradient_y = (sdf_y_pos - sdf_y_neg) / (2 * eps[1])
        gradient_z = (sdf_z_pos - sdf_z_neg) / (2 * eps[2])
        gradients = torch.cat([gradient_x, gradient_y, gradient_z], dim=-1)  # [...,3]
        # 2nd-order gradient (hessian)
        if training:
            assert sdf is not None  # computed when feed-forwarding through the network
            hessian_xx = (sdf_x_pos + sdf_x_neg - 2 * sdf) / (eps[0] ** 2)
            hessian_yy = (sdf_y_pos + sdf_y_neg - 2 * sdf) / (eps[1] ** 2)
            hessian_zz = (sdf_z_pos + sdf_z_neg - 2 * sdf) / (eps[2] ** 2)
            hessian = torch.cat([hessian_xx, hessian_yy, hessian_zz], dim=-1)  # [...,3]
            normal_hessian = (gradients * hessian).sum(dim=-1) / (
                torch.sum(gradients**2, dim=-1) + 1e-5
            )
        else:
            normal_hessian = None
            # hessian = None
        return gradients, normal_hessian

    def forward(
        self,
        xyz_sampled,
    ):
        # xyz_sampled : (rn*sn, 3)
        # plane + line basis
        xyz_sampled = contraction(xyz_sampled, self.aabb).reshape(-1, 3)
        sdf_feat = self.compute_sdf_feature(xyz_sampled)

        inputs_xyz = xyz_sampled
        inputs_feat = sdf_feat.T
        if self.embed_fn is not None:
            inputs_pe = self.embed_fn(inputs_xyz)
        if self.sdf_feat_embed_fn is not None:
            inputs_feat = self.sdf_feat_embed_fn(inputs_feat)
        out_feats = self.sdf_mat(
            torch.cat([inputs_xyz, inputs_pe, inputs_feat], dim=-1)
        )  # (rn * sn, 1)
        return out_feats

    def grid_gaussian_loss(self):
        total_loss = 0.0
        k = self.kernel_size // 2
        for i in range(self.nplane):
            plane_gaussian = self.gaussian2d(
                self.sdf_plane[i].permute(1, 0, 2, 3)
            ).permute(1, 0, 2, 3)
            line_gaussian = (
                self.gaussian1d(self.sdf_line[i].permute(1, 0, 2, 3).squeeze(-1))
                .unsqueeze(-1)
                .permute(1, 0, 2, 3)
            )
            total_loss += torch.sum(
                (
                    self.sdf_plane[i][..., k:-k, k:-k] - plane_gaussian[..., k:-k, k:-k]
                ).square()
            )
            total_loss += torch.sum(
                (self.sdf_line[i][..., k:-k, :] - line_gaussian[..., k:-k, :]).square()
            )
        return total_loss
