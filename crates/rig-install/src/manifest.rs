//! `<root>/manifests/<id>.json`: every path an install wrote, saved after each record.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::{InstallError, Result};

pub fn path_for(root: &Path, id: &str) -> PathBuf {
    root.join("manifests").join(format!("{id}.json"))
}

/// The paths listed for `id`, or `None` when there is no manifest.
pub fn read(root: &Path, id: &str) -> Result<Option<Vec<PathBuf>>> {
    let file = path_for(root, id);
    let text = match fs::read_to_string(&file) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let doc: Value = serde_json::from_str(&text).map_err(|e| InstallError::Failed(format!("manifest: {e}")))?;
    let list = doc
        .get("paths")
        .and_then(Value::as_array)
        .ok_or_else(|| InstallError::Failed("manifest has no paths array".into()))?;
    let mut out = Vec::with_capacity(list.len());
    for item in list {
        let s = item
            .as_str()
            .ok_or_else(|| InstallError::Failed("manifest path is not a string".into()))?;
        out.push(PathBuf::from(s));
    }
    Ok(Some(out))
}

/// Deletes the manifest for `id`, if any.
pub fn remove(root: &Path, id: &str) -> Result<()> {
    match fs::remove_file(path_for(root, id)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// An open manifest. `record` saves the file, so a failed install still lists what it wrote.
pub struct Manifest {
    file: PathBuf,
    id: String,
    paths: Vec<PathBuf>,
}

impl Manifest {
    /// Opens the manifest for `id`, keeping the paths of an earlier run of the same plan.
    pub fn open(root: &Path, id: &str) -> Result<Self> {
        let paths = read(root, id)?.unwrap_or_default();
        Ok(Self { file: path_for(root, id), id: id.to_owned(), paths })
    }

    /// True when `path` is already listed.
    pub fn contains(&self, path: &Path) -> bool {
        self.paths.iter().any(|p| p == path)
    }

    /// Adds `path` in memory only; `flush` saves it. Used for many entries at once.
    pub fn stage(&mut self, path: &Path) {
        if !self.contains(path) {
            self.paths.push(path.to_owned());
        }
    }

    /// Saves the manifest with every staged path.
    pub fn flush(&self) -> Result<()> {
        self.save()
    }

    /// Adds `path` and saves. A path already listed is not added twice.
    pub fn record(&mut self, path: &Path) -> Result<()> {
        if self.paths.iter().any(|p| p == path) {
            return Ok(());
        }
        self.paths.push(path.to_owned());
        self.save()
    }

    fn save(&self) -> Result<()> {
        if let Some(dir) = self.file.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut listed = Vec::with_capacity(self.paths.len());
        for p in &self.paths {
            let s = p
                .to_str()
                .ok_or_else(|| InstallError::Refused("path is not UTF-8".into()))?;
            listed.push(s);
        }
        let doc = json!({ "plan": self.id, "paths": listed });
        let text = serde_json::to_string_pretty(&doc).map_err(|e| InstallError::Failed(e.to_string()))?;
        let tmp = PathBuf::from(format!("{}.tmp", self.file.display()));
        fs::write(&tmp, text)?;
        fs::rename(&tmp, &self.file)?;
        Ok(())
    }
}
