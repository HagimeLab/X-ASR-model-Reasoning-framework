use anyhow::{bail, Context, Result};

pub struct Audio {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

pub fn read_wav_16k_mono(path: &str) -> Result<Audio> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open wav {path}"))?;
    let spec = reader.spec();
    if spec.channels != 1 {
        bail!("只支持单声道，当前 {} 声道: {path}", spec.channels);
    }
    if spec.sample_rate != 16000 {
        bail!("只支持 16k 采样率，当前 {}: {path}", spec.sample_rate);
    }
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .context("read f32 samples")?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect::<Result<Vec<_>, _>>()
            .context("read i16 samples")?,
        (hound::SampleFormat::Int, 24) => {
            let scale = 1.0f32 / 8_388_608.0;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<Vec<_>, _>>()
                .context("read i24 samples")?
        }
        (hound::SampleFormat::Int, 32) => {
            let scale = 1.0f32 / 2_147_483_648.0;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<Vec<_>, _>>()
                .context("read i32 samples")?
        }
        (fmt, bits) => bail!("不支持的 wav 格式: {fmt:?}/{bits}bit: {path}"),
    };
    Ok(Audio {
        sample_rate: spec.sample_rate,
        samples,
    })
}
