//! Prints the rig detected on this machine as pretty JSON.
//! Run: `cargo run -p rig-detect --example detect`

fn main() {
    let rig = rig_detect::detect();
    println!(
        "{}",
        serde_json::to_string_pretty(&rig).expect("a Rig always serialises")
    );
}
