# Third-Party Notices

RPhoton ports shaders from [Photon Shaders](https://github.com/sixthsurge/photon) (`Copyright © 2021-2025 Benjamin Stott ("SixthSurge")`, see [LICENSE](LICENSE)). Photon incorporates code from the following third-party projects whose license notices are retained verbatim below (and included in `LICENSE` inside the `.hshader` archive, since Horizon Shader API 0.2 packages only `README.md`, `LICENSE`, `LICENSE.md`, `LICENSE.txt`, and `icon.png` alongside manifest/WGSL/textures).

## 1. Academy Color Encoding System (ACES)

Used in: `shaders/tonemap/aces.wgsl` (from Photon `shaders/include/post_processing/aces/license.md`).

```text
#License Terms for Academy Color Encoding System Components #

Academy Color Encoding System(ACES)
software and tools are provided by the Academy under the following terms and
    conditions :
    A worldwide,
    royalty - free,
    non - exclusive right to copy,
    modify,
    create derivatives,
    and use,
    in source and binary forms,
    is hereby granted,
    subject to acceptance of this license
        .

    Copyright © 2015 Academy of Motion Picture Arts and
    Sciences(A.M.P.A.S.)
        .Portions contributed by others as indicated.All rights reserved.

    Performance of any of the aforementioned acts indicates acceptance to be bound by the following terms and conditions :

    *Copies of source code,
    in whole or in part,
    must retain the above copyright notice,
    this list of conditions and the Disclaimer of Warranty.

        * Use in binary form must retain the above copyright notice,
    this list of conditions and the Disclaimer of Warranty in the documentation and /
        or other materials provided with the distribution.

               * Nothing in
           this license shall be deemed to grant any rights to trademarks,
    copyrights,
    patents,
    trade secrets or any other intellectual property of A.M.P.A.S.
        or any contributors,
    except as expressly stated herein.

            * Neither the name
        "A.M.P.A.S." nor the name of any other contributors to
        this software may be used to endorse
        or promote products derivative of
        or based on
           this software without express prior written permission of A.M.P.A.S.
        or the contributors,
    as appropriate.

    This license shall be construed pursuant to the laws of the State of California
    ,
    and any disputes related thereto shall be subject to the jurisdiction of the courts therein
            .

        Disclaimer of Warranty :
    THIS SOFTWARE IS PROVIDED BY A.M.P.A.S.AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
    INCLUDING,
    BUT NOT LIMITED TO,
    THE IMPLIED WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE,
    AND NON - INFRINGEMENT ARE DISCLAIMED.IN NO EVENT SHALL A.M.P.A.S.,
    OR ANY CONTRIBUTORS OR DISTRIBUTORS,
    BE LIABLE FOR ANY DIRECT,
    INDIRECT,
    INCIDENTAL,
    SPECIAL,
    EXEMPLARY,
    RESITUTIONARY,
    OR CONSEQUENTIAL DAMAGES(
        INCLUDING,
        BUT NOT LIMITED TO,
        PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
        LOSS OF USE, DATA, OR PROFITS;
        OR BUSINESS INTERRUPTION
    ) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
    WHETHER IN CONTRACT,
    STRICT LIABILITY,
    OR TORT(
        INCLUDING NEGLIGENCE OR OTHERWISE
    ) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
    EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

    WITHOUT LIMITING THE GENERALITY OF THE FOREGOING,
    THE ACADEMY SPECIFICALLY DISCLAIMS ANY REPRESENTATIONS OR WARRANTIES WHATSOEVER RELATED TO PATENT OR OTHER INTELLECTUAL PROPERTY RIGHTS IN THE ACADEMY COLOR ENCODING SYSTEM
    ,
    OR APPLICATIONS THEREOF,
    HELD BY PARTIES OTHER THAN A.M.P.A.S.,
    WHETHER DISCLOSED OR UNDISCLOSED.
```

## 2. Eric Bruneton — Precomputed Atmospheric Scattering (BSD 3-Clause)

Used in: `shaders/sky/atmosphere.wgsl` (`atmosphere_scattering_uv`, from Photon `shaders/include/sky/atmosphere.glsl`).

```text
Mapping functions from Eric Bruneton's 2020 atmosphere implementation
https://ebruneton.github.io/precomputed_atmospheric_scattering/atmosphere/functions.glsl.html

License:
Copyright (c) 2017 Eric Bruneton
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
may be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## 3. David Hoskins — Hash Functions (MIT)

Used in: `shaders/shared/noise.wgsl` (`hash1_f` to `hash4_v3`, from Photon `shaders/include/utility/random.glsl`).

```text
Float hash functions from https://www.shadertoy.com/view/4djSRW
License:
Copyright (c)2014 David Hoskins.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
