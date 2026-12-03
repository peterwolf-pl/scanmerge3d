import SwiftUI

struct SurfaceCoverageView: View {
    let cells: Set<FloorCell>
    var body: some View {
        Canvas { context, size in
            guard let minX=cells.map(\.x).min(), let maxX=cells.map(\.x).max(),
                  let minZ=cells.map(\.z).min(), let maxZ=cells.map(\.z).max() else { return }
            let step = min(size.width/CGFloat(maxX-minX+3),size.height/CGFloat(maxZ-minZ+3))
            let x0=(size.width-CGFloat(maxX-minX+1)*step)/2
            let z0=(size.height-CGFloat(maxZ-minZ+1)*step)/2
            for c in cells {
                let r=CGRect(x:x0+CGFloat(c.x-minX)*step,y:z0+CGFloat(c.z-minZ)*step,
                             width:max(0.5,step-0.5),height:max(0.5,step-0.5))
                context.fill(Path(r),with:.color(.green.opacity(0.7)))
            }
        }
        .background(.black)
        .accessibilityLabel("Top-down observed depth sample locations; not a completeness map")
    }
}
